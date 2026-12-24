# Changelog

## [Unreleased]

### Added

- **How often does the network fail if the forecast is wrong?** A placement with
  draws says in which share of them it loses traffic, how much of the offered
  volume is lost, what 90% of the draws with positive demand deliver of it, and how
  often each limit is broken. The numbers are given for all demands and for each
  `priority`. `bw_levels` in the study settings gives other shares than 90%.
  `significance` adds
  exact binomial intervals, and it no longer needs claims. The healthy network at the
  mean demand stays apart. The text, `--json`, `placement_losses` in Python and the
  study metric `draw_losses` give the same numbers, and so does the Study screen:
  **How often and how much does the network lose?** has a row for each variant
  and a choice of the priority. See
  [Plan for a forecast that can be wrong](docs/uncertain_demand.md).
- **Do two answers rest on the same draws?** `compare` and `diff` compare the
  demand and the common failures of each draw. A comparison says in how many draws
  the demand differs and gives no added mean delivery for such a pair. `diff`
  matches the cases of drawn demand by the number of the draw, also without
  failures, and gives no change between answers to different demand. Draws that only
  the longer of two samples has are counted apart.
- [Local acceptance](docs/development.md#check-a-commit-before-merging).
  `python3.13 -I dev/accept.py WORK` runs the CI checks against published
  dependencies or selected local commits and reports any missing checks.
  The verdict identifies release checks and compares local commits with
  the CI pins. The wheel job also runs `twine check --strict`.
- **Maintenance, health and automation in a time run**. `TimeRun.plans`, `tasks`
  and `health` give what each plan finished, the phases of each task, when each
  group broke its health policy and which bound, when automation drained it, and
  what work and drains waited for. The answer's text, `--json` and
  `timeline_view` say the same. A `disputed` run names the instant and the
  members. The Case screen draws lost traffic, health, drains and work on one
  time axis.
- **Campaigns in a time run**. `TimeRun.campaigns` gives the stages of each
  campaign, when it was sick or displaced, how many different targets were
  affected and how it ended. `TimeRun.values`
  gives how many targets had each value of a field over time, the largest number
  of different values at once and how long there were so many. A task shows each
  time it worked and when a failure interrupted it. The answer's text, `--json`
  and `timeline_view` say the same. The Case screen draws the stages and the share
  of targets with each value on its time axis. An element that several plans work
  on has a line under each plan, and the campaign lists the targets that it
  affected. It needs a NetLab-Model that reads campaigns and writes the type of
  each item of a list or a map.
- **Campaigns that give links another capacity**. A `gate` and the Case screen use
  the capacity that a link has at that time, also as its configured one and in the
  capacity of a route or a place on the map. It needs a NetLab-Model, a NetLab-Sim
  and a NetGraph with capacities that change with time.
- **Campaigns in `compare` and `diff`**. The new study metric `campaigns` gives
  the share of runs that finished or closed a campaign, the time to finish, the
  targets affected, the unhealthy time, and how many values of a field were mixed
  and for how long. Claims can use each of them. `netlab diff` gives them for
  every campaign and field. It subtracts two runs only if the same values break
  the same elements with the same odds at the same times.
- **Maintenance and health in `compare` and `diff`**. The new study metrics
  `maintenance` and `health` give the tasks done, left and interrupted, the end of
  the work and its waits for one plan, and the unhealthy groups, their time and
  the drains of automation for one policy. `netlab diff` gives them for every plan
  and policy.
- **Does the work end in time?** If a question has `finish_by`, the text, `--json`
  and the Case screen say whether all work was over by then, how late it was, and in
  what share of the runs. `TimeRun.finish` and `TimeStudy.in_time` give the same in
  Python, the study metric `finish_by` compares variants and `diff` compares two
  runs. See [the deadline](docs/time_runs.md#ask-whether-the-work-ends-in-time).
- **Schedule of the work**. The answer of a time question has a table of what was
  under way on which targets, from when to when, and what it waited for, with the
  work of campaigns and of their way back. A long table keeps its two ends and
  counts the rest. `netlab inspect --timeline` prints all of it.
- **Time of a loss**. Below the lost volume the text says how long traffic was lost.
  If the run recorded its delivery, it also gives the greatest rate.
- **`netlab diff` of two run records**, such as two rows of one study.
- **A gate reads the demand of its time**. If demand changes with time, each
  check of a `gate` places the demand of the forecast's instant. For example, work
  that would lose traffic by day waits for the night. A state is solved again only
  if its demand differs. It needs a NetLab-Model and a NetLab-Sim with demand that
  changes with time.
- **Failures on the time axis of Case**. If a run has work, health policies or
  campaigns, a line shows when each element failed and was repaired, with its
  failure set and effect. The list of events also names an announced outage and
  the time from which it is known. Announced outages need a NetLab-Model and a
  NetLab-Sim that read them.
- **Weights of the causes of a case**. `Case.cause_weights` gives each set of
  causes that happened together with its exact weight, so a script can split the
  loss by kind of failure. It is `None` if the answer does not record them. The
  screens read the same weights.
- **Modelling patterns**. A [page](docs/patterns.md) with complete models for three
  questions that have no field of their own: a service at two sites, a service
  that needs a data centre, and the operators' access during an outage.
- **Capacity left in Python**. `case.capacities` gives it for each link
  direction, under the keys of `case.loads`.
- **What extra capacity buys**. `netlab run` and `netlab compare` give, for each
  variant against the baseline, the added CAPEX, the added limit, the added mean
  delivery at the planned demand and the CAPEX per unit of each gain. Only the
  equipment that the author priced is counted. A pair without a price says why:
  the rows carry different demand or failure laws, the limit grew by one step of
  the search, there is no gain, or the variant saves money. A model without
  prices keeps the gains. Over several seeds the price is the median of the
  pairs that have one, with the count of the others by reason. The answer also
  says how many earlier lines now join other devices. The numbers are in
  `--json`, `comparison_view` and `summary_view`.
- **What does the extra capacity buy?** The Study screen compares any two variants
  below the bottleneck: the largest scale and what holds it before and after, the
  added CAPEX, both gains, their prices and the reconnected lines.
- **Recipe step `augment`** in the built-in steps. A run keeps the capacity of
  each raised link before and after. It needs a version of NetLab-TopoGen that has
  the step.
- `netlab diff BEFORE AFTER` and Python `diff` compare two saved run
  directories after edits to the original files. See which inputs changed,
  match rows by coordinates and read the shift in each comparable answer.
  The report checks effective demand matrices, denominators and search
  grids, failure selections and outage schedules on shared equipment.
  It also checks what fails together through domains, chains and conduits.
  It flags changes in failure and repair times, verdicts and losses by
  demand, and explains omitted differences.
  The JSON report includes every case and the share of draws it represents.

### Changed

- Removed the Python function `netlab.metrics.paired.normalize_pair`.
- Pass `StaticSelection` and `TimeSelection` to `run`, `ModelJob` and study
  reports. Engine-specific `Outputs` objects are no longer accepted.
- Rerun studies to create `netlab-plan/4` plans. Each file used by a step in
  a YAML study requires both the written and resolved paths, even when the
  publications have receipts.
- Recalculate saved runs. NetLab reads and writes `netlab-run/7` with
  `netlab-answers/7`. Requested link loads stay in `settings.time_outputs.loads`
  even on refusal or overflow. A missing size-limit diagnostic now fails the
  record check when an answered question lacks the requested series.
- **Long times in text**. A time of ten minutes or more reads `3 d 1 h 30 min` and
  not `264600 s`, also on the Case screen and its time axis. `--json` keeps numbers in
  the unit of the model.
- **What work waits for on the Case screen**. The axis names what waits, the limit
  that holds it and how much of it is used. The loss that a gate foresaw is called a
  forecast and stands with the wait. It stood under the heading as an observed loss,
  even of a run that lost nothing. The sum of a plan has a wait of its own for each
  limit. Waits for one limit that follow each other share a label, and each gives its
  own forecast on hover. The end of the run is on the axis. A stretch of the axis that is drawn shorter is explained in the key, and one
  drawn to scale is no longer hatched.
- **Rounded numbers that are compared read in their order**. Text and screens give a
  value and its limit, two moments, a load and its capacity, a ratio of variants and no
  effect, or two readings of a `diff` as many digits as it takes. A forecast of 1/3 read `0.3333` past a limit of
  `0.33332`, and a confidence level of 99.999% read `100%`.
- **Name of the stability reading**. Tables call `time_metrics.largest_convergence`
  `latest start of stable forwarding`. With work in the run it is usually the end of
  the last task and says nothing about how fast routes converge.
- **Metrics of one part need its name**. If a question has several campaigns, set
  fields, maintenance plans or health policies, `netlab check` and `netlab run`
  refuse a study that measures one of them without naming it. Its table had a row
  of `none` for each reading.
- **No availability for drawn demand**. `BAC`, `BW@X` and the reliable rates of
  `cost_power` divide by the healthy delivery at the mean demand. A draw that asks
  for less counted as a loss, so these readings are now not established and say why.
- **What does the extra capacity buy?** on the Study screen is left out if no two
  variants have an answer to it.
- **Limits by class**. `max_loss`, `max_loss_ratio` and `max_delay` are read as a
  number or a list of `{demands, limit}`. Every answer, screen and gate names
  what a limit selects as the author wrote it, such as `priority <= 1`. `Delay`,
  `Outcome.violations` and `targets` give the place of the limit in the list as
  `key` and the selection as `demands`. The map from an address is gone.
- Maintenance gates reuse a check when a task repeats the same action under
  the same conditions, for example a soft drain before and after a shutdown.
  A wait still reports the instant of the blocking state in the current forecast.
- **Maintenance gates look ahead**. A gate asks its questions on each state from
  the start of the task to its return, and a blocking check has the instant `at`
  of the state. Plans write `phases` and a list of names in `gate`. The fields
  `drain` and `limits` of a plan and `mitigation_time` are gone.
- **Study with several matching questions**. The refusal `Select one placement
  question from [...]` names the field to write, `study: {placement: ...}`. The
  same holds for the other kinds of question.
- **Load of a link after a partial failure**. If a failure takes some circuits
  of a link, its load is now a share of the capacity left and not of the whole
  one. The Case screen, `case_view`, `facts` and `--json inspect` divide by the
  number that `max_utilization` is judged by, so a link that breaks the bound at
  100% no longer reads 50%. The screen adds the configured capacity if it
  differs. A link without capacity left has no share, and a hard drain or a drop
  closes its direction in a run in time too. The text reads 100% only if the
  exact share is one. Load rows give `capacity`
  and `configured`, and their `basis` is `in_force`, as in a run in time. Old
  records give the new numbers too.
- **Load of several scopes on the Case screen**. The color and the share of a
  link count the traffic of all domains and meshes over it. Before, only the
  largest of them counted.
- **Runs with different horizons are not subtracted**. `comparison_view`,
  `netlab compare` and the Study screen keep both values of such a pair, say that
  the horizons differ and give no difference, ratio or median. Before, only a
  claim checked this. `netlab diff` also gives no difference between time questions
  with another `quiet_time`, `finish_by` or `controller_phase`.
- **A new directory for each run**. `netlab run` and `netlab build` save a new
  directory under `results/`. Explicit `--output-dir` checks directory permissions
  and refuses occupied record or plan names before solving.
- **Files are not replaced by default**. **BREAKING** In Python, `run_jobs` and
  `write_plan` refuse to replace existing files. Pass `overwrite=True` to replace
  them.
- **Version of NetLab-Sim**. A time question is refused before any question runs if
  the installed NetLab-Sim is not a version that this NetLab takes. The refusal gives
  both versions and the install command. `pip install -U netlab` keeps an earlier
  NetLab-Sim, and such a run failed with an internal error.

### Fixed

- Site capacities show the model's default rate unit, `Gb/s`, when the
  network leaves it implicit.
- `netlab.run` with `StaticSelection(loads=True)` keeps directional link loads
  at the best feasible scale. Published jobs also use the search's own readings.
- Opening a run checks the stated limits and the capacity of the busiest
  direction against the recorded model. Changing or removing a utilization
  limit can no longer turn a violation into a passing verdict.
- The text of `diff` uses the same units for lost traffic as `inspect`.
  For example, 4 Gb/s lost for 1 ms is shown as 4 Mb.
- When one run has no model, `diff` reports “reading unavailable” for
  link counts by capacity. It compares rate units only when both are known.
- Case explains when link loads are missing because the search found no
  feasible scale for that case.
- Study compares medians on the same points as the terminal, including
  **Delivered under failures** and **Scale** in studies without seeds.
  For example, if one design has readings at loads 1 and 2 and the other
  only at load 2, the column compares both designs at load 2. Draw counts
  still include every available draw.
- Study labels medians and counts as “points” when the comparison varies
  by load or another coordinate besides the seed. It says “seeds” when
  the seed alone identifies each point. CAPEX and Power also show which
  points the median uses and how many were excluded.
- `build_failure_policies` preserves exact probabilities when a weight fits
  in a float but its decimal spelling changes the value. For example, weights
  1/16777216 and 1 now give the first mode a probability of exactly 1/16777217.
  Rebuilding an affected policy can change the draws for the same seed.
- When checking a run, NetLab matches the groups and values of recorded
  limits to the model. A misplaced limit can no longer hide a violation
  in draw statistics.
- Draw statistics, case targets and gate forecasts include `max_excused`.
  Its values are rates. A failed endpoint can excuse traffic even when no
  traffic is lost in transit.
- A replayed table can have a link down without saying why. Case now says
  “Cause not recorded” and Python exposes `case.causes_known`. The weight of
  the empty set of causes is preserved.
- **Incomplete screen summaries**. NetLab rereads the record when a cached
  summary lacks fields such as the flag that says link loads were recorded.
- **Warnings in Python**. A live `Run.warnings` now reports unmatched link ends
  just as a published run does.
- **Loss on a replayed table**. Case and Tables now distinguish the measured
  total loss from the split by path and capacity, which a replay cannot give.
  They used to report zero for those readings.
- **Case after a link to the case already open**. If the link named no snapshot, another
  one or another axis, the Case screen said that it could not show the answer. The link
  from Case to the link loads could also name records from before the last run.
- **`netlab run --loads` of a study with metrics** was refused with `settings do not
  match the report's readings`. It now records the loads of every row and keeps the
  tables that `time_outputs` of the study asks for.
- **Case screen after a failure of one of several links with one address**. If a
  static question of the same record had cases, the screen failed with
  `unhashable type: 'list'`.
- **Median of a time** in the table of a study was rounded to four digits. Work that
  ended just after a deadline seemed to end at the deadline.
- **Place of a missing field in a study**. A refusal about a field that a record
  does not have named `<records#1>` in place of the file, line and column.
- **`netlab diff` of a file** failed with `[Errno 20] Not a directory`.
- **Healthy case with a cause that changes nothing**. A cut of an empty duct
  leaves the network whole, and its case merges with the healthy one. Then
  `alpha_star`, `delivered`, `bac` and `cost_power` were `not established`, a
  comparison had no healthy load and no added limit, and `netlab diff` compared
  the healthy network with the cut. All of them now recognize it by its state:
  nothing is down, drops traffic or lost a circuit. The case keeps its causes.
- **Replay of a drained network**. A replayed table recorded under a drain counted
  as the healthy network. Reports and `netlab compare` now find no healthy
  reference there.
- **Replay of a network with failures, in text**. `netlab inspect` said `no failure`
  for a table recorded with a link down, and `netlab diff` called its loss
  healthy. They now name what is out of service, and `diff` writes `loss`. The
  screens say `Cause not recorded`.
- **Random failures in the list of runs**. A run whose links failed only after its
  start was shown as `No failure`. The screens now count every random failure of
  a run, under the kind `random_failures`.
- **Failures of an installed version**. The text and the screens named a failure
  that follows a value of a campaign `random_failures` and always said `down`.
  They now give its failure set and its effect, `down` or `drop`, also for a failure
  at the start of the run.
- **Reference of a state with work**. If maintenance took an element down with
  `effect: down`, `alpha_star`, `delivered` and `bac` of that state were `not
  established`. They now read the state without further failures.
- **Demand of a question with `at`**. If demand changes with time, the bottleneck
  of a `max_scale` counted the demand at scale 1 and not at `at`. `compare` and
  `diff` took draws at different times of day for the same demand.
- **`netlab diff` of time runs with drawn demand** subtracted runs that offer
  different demand. It now names the difference and gives both values.
- **Replay of a table under drawn failures**. `netlab diff` and the Study screen
  stopped with `KeyError: 'rows'`.
- **Questions that only a gate can ask**. If demand changes with time, `netlab run`
  without `--question` refused each question of a `gate` and exited with 1, although
  the time question had an answer. It now leaves them to the gate and says so in one
  line, and so do `netlab.run` without `names` and studies.
- **One unit for lost volume**. The text gave `24 Gb/s·s`, tables `Gb/s × s` and Case
  `24 Gb`. All of them now give `24 Gb`, or Mb if the unit of time is a millisecond.
  The amounts are the same. Quantities in Python and `--json` still have the pair of
  units.
- **Loss over time from `netlab run`**. `--loads` recorded the traffic of links
  but not the delivery over time, so Case had no loss on its time axis and no map
  for an interval. It now records both. If a record has no delivery over time,
  Case names the option.
- **Numbers of a time run in Case**. A long number such as `about 31.9162473076`
  had other digits than the axis and the tables. It is now rounded as they are.
  The text of the answer and the record keep the exact value. The title of the
  time axis promises the loss only if the run recorded it.
- **Broken limit in a wait**. `TimeRun.tasks` and `health` now name the `demands`
  of a limit that a `gate` found broken, as `TimeRun.events` does.
- **Replay of a table from a network with failures**. Its delivery no longer
  counts as the healthy one in summaries, reports and screens.
- The Case screen failed on a run with a maintenance plan without phases. It now
  shows such work as in service.
- The text of an answer, the Case screen and `netlab diff` stopped with
  `unhashable type: 'dict'` if a maintenance plan, a health policy or a campaign
  selects links. They now name each link with its ends.
- `run` stopped with `list index out of range` when a plan without phases had a
  `gate`.
- `run` stopped with `unhashable type: 'dict'` when automation had drained a link
  of an entry with several pairs of ends and a plan asked its `gate`.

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
- **Saved-run viewer**: Browse long case lists by offset and search large topologies by link, endpoint or other object. The workspace and Python `RunExplorer` page through checked evidence and load focused topology and wire delay on demand. In the workspace, [compare a static case with recorded delivery](ui/README.md#compare-a-case-with-recorded-delivery) at a selected instant when the conditions match. Copy a checked case and object selection with its view and any selected demand and instant, then restore it in another session with the same run file.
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
