# Changelog

## [0.12.0] - 2026-12-30

The redesigned workspace lets you draw a network or generate it in steps, ask
questions about it and follow each answer to one link in one failure. NetLab also
answers three kinds of questions that 0.11.0 could not: how often a network loses
traffic when the demand forecast is wrong, what happens while work, automation and
staged releases change the network, and what differs between two saved runs.

Update with `python -m pip install -U netlab` and review the
[changes to installation, files and models](#installation-files-and-models).
The same file can give other numbers, above all with `centralized_te` meshes,
with `random_failures` over time and with a recipe that uses `sizing`.

### Changed

#### Installation, files and models

- **Physical routes**: model checks count links without a `via` between the
  ends of carriers that a declared failure can cut, including chains of `segments`
  and ends in a room when a node is placed in the building.
- **Unread facts**: model checks warn if no routing reads an `asn` or a timer of a
  routing domain, for example without `routing: bgp`.
- **Installation**: **BREAKING** Require `ngraph>=0.30.0,<0.31`,
  `netlab-model>=0.5.0,<0.6`, `netlab-topogen>=0.11.0,<0.12` and
  `netlab-sim>=0.4.0,<0.5`. NetLab-Sim now comes with every installation, because
  static questions use its BGP rules, and the extra `sim` is gone. Write `netlab`
  where you had `netlab[sim]`. The new extra `geography` adds what maps from Census data
  and traffic by gravity or random hose need, in place of `netlab-topogen[geography]`.
- **Saved records and plans**: **BREAKING** Records, plans and answers of 0.11.0 do not
  open. Only the new formats do: `netlab-run/10`, `netlab-plan/4` and
  `netlab-answers/10`. Run the models and studies again. A program that reads the answers
  itself finds the renamed and added fields under **Answers files** in the [changes of
  NetLab-Model](https://github.com/networmix/NetLab-Model/blob/v0.5.0/CHANGELOG.md).
- **Saved models**: **BREAKING** `netlab_model.load_model` does not open a model that
  `save_model` of 0.4.1 wrote. Build it from its source and save it again. YAML that
  `netlab build --save-model` wrote is a source like any other.
- **Where results go**: **BREAKING** Without `--output-dir`, `netlab run` and
  `netlab build` save to a new directory such as `results/fabric-1` and print its name.
  Before, they wrote to the current directory and replaced earlier files. A given
  `--output-dir` must not hold a record or plan with the same name.
  `build --save-model PATH` writes the model to `PATH`, as before.
- **Model files**: **BREAKING** Maintenance plans with `drain`, `limits` or a single
  name in `gate`, `mitigation_time`, and a map in `max_loss` or `max_delay` are
  refused. The [changes of NetLab-Model](https://github.com/networmix/NetLab-Model/blob/v0.5.0/CHANGELOG.md)
  give the new form of each.
- **Heads of tunnels**: **BREAKING** a controller now also lays LSPs over paths that it
  left unused in 0.11.0. If such a path fails, a time question can need `switchover` on
  the node where the tunnel begins. It is then refused with
  `write switchover for this tunnel head`, where 0.11.0 answered. Write
  `switchover: false` if the head does not move traffic to another tunnel by itself.
- **Recipes**: **BREAKING** In the `traffic` step, change `model: hose`
  to `model: random_hose` and rename the optional `hose` settings block to
  `random_hose`. Each sample draws one symmetric matrix. The same seed and
  settings give the same matrices as before. The step `equipment` refuses a role in
  `platforms` or a pair of roles in `optics` that the model does not have, and `ports` a
  platform in `ports_per_card` that no device has. 0.11.0 ignored them, so a misspelt role
  in `platforms` could leave its devices without a platform and its cost. Correct or remove
  the name, or write `unused_names: allow` if one table serves several designs, each of which
  still has to declare every component that the table names. The [changes of
  NetLab-TopoGen](https://github.com/networmix/NetLab-TopoGen/blob/v0.11.0/CHANGELOG.md)
  have the rest, among them what to do with a map from Census data that you have saved.

#### Answers that can differ from 0.11.0

- **Failure events**: `TimeRun.events` identifies case, campaign value and random
  process failures in a structured `cause`. A failure set can share a name with
  the failed element.
- **Delay limits**: Placement can judge a limit from a proved range of timely
  delivery. The readers give both endpoints in Python, in text, in Case and
  Results and in the Cases table and its CSV.
- **Recovery paths**: A route walk checks installed tunnel continuations at
  their routers. A path that loses its binding SID stops there, even when
  the next physical direction can still carry other paths.

- **Capacities from `sizing`**: **BREAKING** the same recipe can give the links of a site other
  capacities, and so another cost and other losses. The step now sizes for the whole shortest
  paths, also within a city. Before, PoPs with equally long routes to the other city shared
  the traffic, however far each was from the data centre. For example, a data centre has
  access links of metric 1 and 5 to two PoPs with equal routes onward. The first PoP now gets
  the capacity for all of the traffic, where each had half. If the routing divides the traffic
  in another way, as with `centralized_te`, `check`, `preview` and `run` now refuse the
  recipe until the step states `split_over_pops`: `even` for equal shares of the PoPs of a
  city that have a shortest route to the other city, or `ecmp` for the shortest paths. See
  [Traffic of a city with several
  PoPs](https://github.com/networmix/NetLab-TopoGen/blob/v0.11.0/docs/recipes.md#traffic-of-a-city-with-several-pops).
- **`centralized_te` meshes**: **BREAKING** The same file can give other loads, losses and
  verdicts, also without a failure. A controller now lays the LSPs of all pairs of a head
  and a tail in one priority in rounds, one LSP at a time, on what the LSPs before it
  leave of each link. Before, the pairs did not see each other. Two pairs with 8 Gb/s each
  and a common link of 10 Gb/s both chose that link and delivered 5 + 5 Gb/s. Now one part
  of the LSPs takes the detour, and 8 + 8 Gb/s arrive. An LSP whose share fits on no path
  is planned with less, `count: {up_to: N}` is chosen for each pair, and the next priority
  gets what the plans of the older ones leave, not what their traffic leaves. A mesh with
  `mode: combine` sends a demand to the tails of least metric, in equal shares at one
  metric, where the tail with the most room came first before. If not everything fits,
  all demands of a priority now share the room in proportion to what they ask, before an
  LSP is laid: 14 and 8 Gb/s over 20 Gb/s get 13 and 7. A name decides only the last unit
  of `resolution` and which whole LSP is laid first, so with few LSPs it can still change
  a loss. See [how a controller lays
  LSPs](https://github.com/networmix/NetLab-Model/blob/v0.5.0/docs/language.md#how-a-controller-lays-lsps).
- **Meshes in placements**: what a demand loses after a failure can change by a unit of
  `resolution` for each LSP, also with `admission: controlled`, and so can a verdict. See
  [how demands share the LSPs](https://github.com/networmix/NetLab-Model/blob/v0.5.0/docs/language.md#how-demands-share-the-lsps).
- **Meshes over BGP**: a placement or maximum scale whose demands all belong to meshes in a
  domain with `routing: bgp` can give another answer. Before, the LSPs ran from the source
  to the destination across all AS numbers. They now stay inside each AS and follow the
  exits that BGP chooses. Run such questions again.
- **One-way links under BGP**: **BREAKING** A static question uses an internal link only
  while it has capacity in both directions, with either IGP. If a direction goes down,
  traffic follows another route or is lost. Time questions refuse a one-way link or
  a directional `down`. Give the link capacity in both directions or remove it.
  Select the whole link for a carrier outage, or use directional `drop` if routing
  messages should still pass.
- **Meshes in time questions**: **BREAKING** Before and after a failure, a run now settles
  at the rates that a placement question gives. In 0.11.0 the two could differ, mostly
  by a unit of `resolution` for a demand and by more in two cases: demands of a mesh with
  the same ends all began with its first LSP, and the controller did not see traffic
  beside the meshes and placed LSPs on links that older traffic had filled. Outside a
  temporary loop, a router with several equal paths now divides the traffic of a pair
  together, whether it came in a tunnel or beside one. Before, it divided each part alone,
  and the name of a link could decide where an odd unit went, so loss could be too high or
  too low. Records and answers name the LSPs of a tunnel in `lsps`, in place of `weight`.
- **Tunnels in a temporary loop**: **BREAKING** Loss and downtime of time questions with a
  mesh could be too low, down to zero, or too high in 0.11.0 if traffic turned back while
  routers installed new tables. Run such questions again.
- **Pairs of a demand in time questions**: **BREAKING** on a full link, each pair of a demand
  with `mode: pairwise` now competes for capacity as a demand of its own, as it already did in
  a placement question. In 0.11.0 the pairs competed together, so the loss of each demand and
  the total loss can change. For example, with a `resolution` of 1 Gb/s, a demand of 16 Gb/s
  and four pairs of 1 Gb/s each meet on a link of 10 Gb/s. The pairs lost 2 Gb/s and now lose
  4. Run time questions with such demands again.
- **Links that lose traffic for each other**: if demands cross full links in opposite
  orders, a time question now settles at the rates of a placement question or is refused
  as well. In 0.11.0 the two could differ. A refusal names the priority, the links and,
  in a time question, the moment. See [sharing within a
  priority](https://github.com/networmix/NetLab-Model/blob/v0.5.0/docs/language.md#sharing-within-a-priority).
- **Random failures in time**: **BREAKING** A `loss_over_time` question with
  `random_failures` can give other numbers for the same `seed`. Run both sides of a
  comparison again. If a rule stated random failures and no question stated
  `random_failures` itself, those failures had no effect. They now run. A `gate`
  question with `iterations` has draws of its own.
- **Probabilities of failures**: **BREAKING** `build_failure_policies` could write a
  weight that the model reads as a slightly different number. It now keeps the exact
  one. Build such policies again. Their draws can differ for the same `seed`.
- **Shared failures** (**BREAKING**). Remove `expand_groups` from failure policies.
  To fail the members of a domain together, select the domain itself, for example
  `domains: duct`. A selection such as `links: spur` fails the link without failing
  the domains that contain it. Physical dependencies still apply. If the old policy
  drew one of several members of the same domain, use a mode that selects the domain
  and give it the combined weight of those draws. Run both sides of a comparison again.
  If both rows select the same domain with different members, Study can show the
  readings side by side. The two failure laws differ, so Study gives no price for the
  change in mean delivery.
- **Load of a link after a partial failure**: **BREAKING** If a failure takes some
  circuits of a link, `utilization` in load rows divides by the capacity left, as
  `max_utilization` does, and its `basis` is `in_force` instead of `configured`. Before,
  a link that broke the limit at 100% could read 50%. Rows give both capacities.
- **Maintenance gates look ahead**: before work starts, a `gate` checks the whole time
  that it will affect the network, with the demand and the outages known by then.
  Before, it checked only the moment of the start. Work that would do harm later now
  waits. A gate no longer holds work that changes nothing because its element is already
  down, or that another start at the same instant makes safe. Other limits can still
  delay it.

#### Studies and text

- **Maximum scale**: text and screens identify a boundary that proves the next
  step cannot fit. The search can stop once it has that proof.
- **Container CPU quotas**: on Linux, the scheduler uses the CPU quota of the
  process and its visible parent groups when counting usable processors.
- **Time runs**: **Run** in the workspace, `netlab run` and Python's `ModelJob` keep
  delivered traffic over time and recovery steps for ordinary models. Keeping delivery
  also lets you read the volume of excused traffic. `--no-delivery` and `--no-recovery`
  leave them out. See the [time run guide](docs/time_runs.md#run-a-time-question) to
  choose which readings to keep.
- **Tests only for declared effects**: **BREAKING** An effect or a claim that no plan
  declared before the run has its estimate, without an interval or a `p`. A ratio in the
  table of **Study** has no interval either. The claims below the table keep theirs.
- **Study without metrics**: every file that declares a study leaves a plan, from the
  command line, Python and the workspace, and its folder opens as a study. Before, a study
  without metrics left only its records.
- **Interrupted studies**: the plan of a study is saved before its first record and kept up
  to date, so a cancelled or killed study opens with the runs that it has. Before, only the
  records were left. In Python pass `plan_path` to `run_jobs`. See [finish an interrupted
  study](docs/study_plan.md#finish-an-interrupted-study).
- **Rows from recipes**: any free process builds the next row, so `--jobs N` also builds
  `N` rows at once. Before, one process built all rows that shared their first steps.
  Each process keeps the shared steps that it has done for the rows that wait.
  **BREAKING** A step of your own that several rows share can now run several times and
  in several processes, where 0.11.0 ran it once in one process. A step must return the
  same model for the same inputs. If yours keeps state, change it: take a seed from the
  recipe instead of drawing further numbers, and a value from a parameter instead of a
  counter. A file or cache that it writes must stand several calls at once. See [what a
  step can rely on](docs/python.md#compose-recipe-steps).
- **Rows at once**: `netlab run`, `netlab build` and the workspace now run several rows
  of a study together, as many as free memory and processors allow. Before, they ran one
  at a time unless you set `--jobs` or `--rows-at-once`; `--jobs 1` still does that. If
  free memory runs low, NetLab can stop a row and run it again later. In `netlab run` and
  the workspace, idle worker processes also take over some runs of a long timed question,
  but only if the row asks one timed question of a model file and that question needs no
  other answer. The answer is the same for any number of processes. A deadline covers the
  whole row, with all processes that work on it. A workspace row can also use several
  solver threads. In a plan, `workers` is null unless you set it. See [worker processes and
  deadlines](docs/cli.md#published-records-and-exit-codes).
- **Reading many records**: `netlab compare` and `netlab screens` read several records
  at once, as many as free memory and processors allow for the largest of them. Before,
  they read one at a time unless you set `--jobs`. `compare` checks every record in
  full. `screens` does so for each record whose summary is not in its cache from an
  earlier check.
- **Comparison after a run**: `netlab run` prints a study without reading its records
  again, because the process that solves a row also reads what the comparison and the
  summary need. `compare(batch.study, batch)` in Python does the same.
- **Faster failures and records**: a placement question with one source and one
  destination per demand sends its failures to the engine in one call where [the routing
  allows
  it](https://github.com/networmix/NetGraph/blob/v0.30.0/docs/reference/questions.md#controller-placements-under-failures).
  Its answers are also checked and saved faster, and `netlab inspect` adds up the demands
  of a large record faster.
- **Faster start**: NetLab identifies an installed package by its version and its `RECORD`
  file. It no longer reads every installed file or compiles the sources to compare the
  bytecode, which could take more than a second in each command. A package updated during
  a run is still noticed, but a file edited in place is not. Static runs now include
  NetLab-Sim in `provenance.packages` and in any reuse key. See [what identifies a
  package](docs/run_record_identity.md#what-identifies-a-package).
- **Earlier start of a worker**: `netlab run` and `netlab build` start their first worker process
  at once, so it loads Python and the packages while the command reads the files.
- **One check of each answer**: a run checks a finished answer once, just before it writes the
  record, by the same rules as when the record is opened. It checked every answer twice.
  `netlab.run` in Python checks each time answer before it returns, so a wrong one refuses
  its question. A run no longer builds the model again from the text in the record, unless
  `NETLAB_CHECK_EVERY_BUILD=1` is set. Equipment totals that are not those of the model are
  now refused, also in a record that is opened.
- **Cases in Study**: the table names the draw population and the loss period, labels
  unnamed failures by what failed, and links to the source rows. The loss overview says
  when it combines all runs.
- **Excused traffic** appears in `run` and `inspect` even when every case delivers its
  offer. They name the positive-weight case with the greatest excused rate, or the run
  with the greatest recorded excused volume over time. Study and Python give the same
  reading. When Study Cases joins several cases into one row, it names the case with the
  most excused traffic in that row. The table and its CSV give that case's amount. The
  comparison of variants has a row for it among the losses, with the largest value of each
  variant and a link to its case. Excused traffic is taken out of the offer before loss is
  calculated, but `BW@90` and `BAC` compare with the healthy delivery and [count it as
  missing](metrics.md#loss-of-a-failed-site). If nothing else is lost, the summary reads
  `no case loses offered traffic · most excused 80 of 160 Gb/s, case 1`. Planned work
  and `inspect --case` also report the excused rate. A `max_scale` question names the
  most excused traffic at a scale of 1, since a case that asks for less can hold a larger
  scale. `Case.offer` has both rates in Python. The **Run** page gives the
  excused volume of a run or of a chosen interval beside its lost volume.
- **Demands inside separate planes**: **BREAKING** NetLab-Model refuses a question whose
  demands lie in networks that no link joins if a failure or work can take out an end of
  one. See [two sites over parallel planes](docs/patterns.md#two-sites-over-parallel-backbone-planes).
- **A network under planned work** is called by the name of the work, as in `during work of
  plane[1] 100 of 160 Gb/s`. Before, `netlab run` called it `healthy`, also while
  the work had taken a part of the network down. `netlab diff`, the workspace
  and its CSV give the same name, and the map of the case marks what is drained.
- **Labels of a study** that stand for several variants say what is measured, as in
  `delivery without failures` and `CAPEX per Gb/s of delivery without failures`. Before,
  they said `healthy delivery`, also for a variant that has planned work. The names of
  the metrics are the same. In Study, the tooltip of the offered traffic of each variant
  names its work.
- **Coordinates that look alike**: if a study has both the number `1` and the text `"1"`,
  `netlab run` prints them as `release=1` and `release="1"`.
- **Runs with different horizons**: `compare` and the Study screen show both values
  and no difference, ratio or median. Before, they subtracted them.
- **Units and times in text**: a lost volume reads `24 Gb` everywhere, not
  `24 Gb/s·s`, and a time of ten minutes or more reads `3 d 1 h 30 min`. The text also
  says how long traffic was lost. `--json` and Python keep the units of the model.
- **Rounded numbers**: a value and its limit, or two values that are compared, get as
  many digits as it takes to tell them apart. Before, a confidence level of 99.999% read
  `100%`. The pages of the workspace write a share with one decimal place, and with more
  only below 0.1% and above 99.9%. They write a difference of two shares from 0.05
  percentage points on. The tooltips have the exact numbers.
- **Time of convergence**: **BREAKING** `convergence` was the moment from which a run is
  stable, counted from time zero. It is now the longest time from an event until the last
  change of a route that it caused, in `TimeRun.convergence`, `largest_convergence`,
  `time_metrics.largest_convergence` and `--json`. The moment is `stable_from`, and text
  still prints it as `stable from 200 ms`. `TimeRun.convergence` is a reading with a
  `gap`. If something happens after the start of a run, a study needs `recovery: true`
  under `study.time_outputs`. Without it the metric is not established and says so. See
  [Read the results in
  Python](docs/time_runs.md#read-the-results-in-python).

#### Workspace

- **File menu**: numbers in names sort by value, so `line2.yaml` comes before
  `line10.yaml`.
- **Opening results**: after a run in the workspace, Study and the first page of each
  record open at once, because the process that solves a row also stores what they show.
  That page stays in a cache, so a record that you open again shows it at once too, and
  the rest is read after it. The page is computed again if the file, the code of NetLab
  or NetLab-Model, or the version of Python, NumPy or PyYAML has changed. NetLab reads
  the rows of a saved study several at a time and shows the numbers of those read so
  far. Before, there were none until nearly all were read. You can open pages, check
  drafts and start runs meanwhile.
- **Another project**: all tabs of the workspace show one project, and while a run is
  going, no other can be opened. If a different tab opens one, you can discard your
  unsaved changes or keep editing the text as a new model in that project.
- **New pages**: **Model** takes the place of the text editor with its preview, **Run** in
  the header that of the batch panel, and **Results** opens a record or a plan. Study, Case
  and Tables have been rebuilt, and Run is a new page for one run over time. The
  [guide](ui/README.md) and **Help** in the header explain them. The attributes
  `data-preview-state`, `data-source-id` and the others that 0.11.0 described for browser
  automation are gone.
- **Run and edit status**: **Run** and **Stop** share a place in the header across the
  workspace. The status line shows preparation, elapsed time and how many runs have
  finished. After accepting an edit, NetLab shows which network totals changed.
- **Browser**: the workspace needs a browser that can import JSON modules, which
  Chrome does from version 123, Firefox from 138 and Safari from 17.2.
- **Limits of a calculation**: studies can have more than 32 rows and run
  without the former 180-second limit on the whole study. Builds have more
  time, rows can run together, and their memory budgets follow available
  memory. Study and Tables keep reading during a run. Set the [workspace
  limits](ui/README.md#limits) with `netlab ui --build-seconds`, `--solve-seconds`,
  `--row-memory-mib` and `--rows-at-once`.
- **Run options** selects the questions of a single model. The file of a study says itself
  which questions run, so only the deadlines can be set for it.
- **Save** keeps a draft with errors. Before, it refused one.
- **Models over 2 MiB** are checked and can be run without opening their text.
- **Maps** use spherical Mercator, also in the JSON of the geographic views, in place of an
  equal-area projection. Routes follow great-circle arcs, and the scale bar holds for the
  latitude at the center of the map. The map of a model lists nodes without coordinates
  beside it and never puts them at an estimated point.
- **Names of cities**: the map and the tables of a record call a city by the `attrs.name` of
  its place and a node by its city, such as `Atlanta, GA: pop[1]`, with the address in the
  tooltip. A search finds a node by either. A node keeps its address if two cities share a
  name or the record does not say where it stands.
- **Names of generated links**: a link that a recipe made is shown by its two ends, or by
  its full address if parallel links would otherwise look the same. Selections and filters
  keep the full address.
- **Single records in Study**: Study of a record shows only this record. Before, it added
  the records opened before it.
- **Path stretch in Study**: the p99 of a variant is the median over the cases that deliver
  traffic, by weight, and then over the points, as `latency_stretch` and `netlab compare`
  have it. Before, the screen showed a mean.
- **Limits in Study**: a limit speaks of draws only where failures or demand were drawn,
  and of cases elsewhere.
- **Load of several domains and meshes**: the color and share of a link in Case count all
  traffic on it. Before, only the largest part counted.

#### Python

- **Batch results**: `batch[name]` reads the published record from its original
  directory if an output symlink has since changed.
- **`overwrite`**: **BREAKING** `run_jobs` and `write_plan` no longer replace existing
  files. Pass `overwrite=True` to replace them.
- **Rows without memory**: if a row in `run_jobs` raises `MemoryError`, it can be
  published as `refused` and the other rows can continue. See the [workspace
  limits](ui/README.md#limits) for process and run memory caps.
- **Settings of a run**: **BREAKING** `run` and `ModelJob` take
  `StaticSelection` and `TimeSelection`, no longer the `Outputs` of NetGraph and
  NetLab-Sim.
- **Limits by class**: **BREAKING** `Outcome.violations`, `Delay` and
  `targets` of a case view give the place of a limit in its list as `key`, and what it
  selects as `demands`. Write `Delay(key=0, demands="gold", limit=limit)` for
  `Delay("gold", limit)`. Text and screens name the selection as the model writes it,
  such as `priority <= 1`.
- **Python of NetLab-Model**: **BREAKING** `Tunnel`, `TopologyEdge`, `RoutingDomain`, `Cases`,
  `TimeRequest`, `TimedTask`, `case_capacities` and the limits of a `Request` have other
  fields or arguments. A program that uses them directly finds each under **Changed** in the
  [changes of NetLab-Model](https://github.com/networmix/NetLab-Model/blob/v0.5.0/CHANGELOG.md).
- **Rule of a refusal**: **BREAKING** if this version does not compute a question whose answer
  the language defines, the rule in `Outcome.issues` and in `--json` is `not-implemented`.
  Before, it was `release-1`.
- **Rows of delivery over time**: `TimeRun.delivery` has one row for consecutive intervals with
  the same rates and the same losses by cause. Before, a change of routes that left them alone
  also began a row.
- **Tables of `netlab screens`**: **BREAKING** a CSV has a column such as `p99 reason` after a
  metric that is missing in some rows, so read columns by name and not by position. The JSON
  of a table and of an export has `runs` with the number of records `used` and `planned`.
- **Variants in a request**: **BREAKING** a `table_query` that `netlab.views` or `netlab
  screens study` returns for one variant selects it with `variant_keys`, and its `variants`
  is empty. Send the query back as you received it. In a selection of your own `variants`
  still works. Use `variant_keys` if your program can change the type of a value on the way,
  as JSON in a browser turns `20.0` into `20`.
- **Points of a distribution**: **BREAKING** Points in `distribution.series` from
  `netlab.views` and `netlab screens study` no longer have `at_or_above` and `above`. Use
  `curve_share` for the cumulative share in the direction that `distribution.curve` names,
  and `weight` for the weight at the value of the point. `steps` of a series has the curve
  as it is drawn, as `[cases, value]` from the best value to 99.9% of the cases.
- **Logging**: **BREAKING** `netlab.log_config.configure_from_env()` takes no
  arguments. It reads `NETLAB_LOG_LEVEL` and uses `INFO` if the variable is blank
  or unset. To choose the level in Python, call `set_global_log_level(level)`.
- **SVG drawings**: **BREAKING** `GraphVisualizer.draw_box` in `netlab.visualize`
  draws a stroke of width 1 and no longer takes `stroke_width`. `compute_bounds`
  derives the padding from the node radius and half the group padding, so omit
  the `padding` argument.
- **Removed**: **BREAKING** `StudyPlan.source_paths` is gone. `StudyPlan.input_files` has
  the path and the SHA-256 of each input that the study used. It does not permit reading
  them, so pass the files as `inputs` to `preview` or `run_jobs` as before. In place of
  `netlab.metrics.paired.normalize_pair`, call `effect, reasons = paired_effect(...)` of
  the same module with the same arguments. The effect is exact, such as `Fraction(3, 2)`,
  and `float(effect)` gives the earlier `1.5`. If there is no effect, `reasons` says why.
  `screen_source_fact` and `screen_record_identity` are gone from `netlab.views`. The
  first argument of its `topology_view` is now called `source`, so pass it by position.

### Added

#### Questions, models and recipes

- **Risk of a wrong forecast**: a placement with uncertain demand says in what share
  of the draws the network loses traffic, how much it loses, for each `priority` too if
  there are several, and how often each limit is broken. The same numbers are in
  `--json`, `placement_losses` in Python, the study metric `draw_losses` and on the
  Study screen. `significance` adds confidence intervals. Such questions have no `BAC` and
  `BW@`, and `cost_power` prices only the delivery of the healthy network. See
  [Plan for a forecast that can be wrong](docs/uncertain_demand.md).
- **Losses of listed failures**: `draw_losses` and `placement_losses` also read a
  question without `iterations`, such as one that fails each link in turn, and count its
  cases by their exact chances. In Python such a chance is a `CaseShare`, which has no
  number of draws. `worst_lost_ratio` is the greatest share of the demand that is lost in
  one case or draw. See [Verdicts in a model
  study](metrics.md#verdicts-in-a-model-study).
- **Plans below the demand**: if a run keeps the plans of meshes with
  `StaticSelection(plan=True)`, its summary names the case and the demand whose LSPs miss
  the most bandwidth, and `case.lsp_plans` has all of them. `pair_requested` and
  `pair_planned` give the totals for all demands on the pair. Without the plans, the
  summary of a question with meshes says that they were not recorded. See [the summary of a
  run](docs/python.md#read-the-summary-of-a-run).
- **Warnings about quantities**: `netlab check`, `run` and the workspace also warn about
  offered traffic, power of components and capacity of platforms that look like a slip. The
  workspace says them below the outline, with a button that opens the setting. In Python
  `netlab.warnings` gives all warnings of a model.
- **Recipe step `augment`**: raises the capacity of chosen links. The run keeps their
  capacity before and after.
- **Assumption of `sizing`**: the run record keeps `assumptions` of the step, which says
  how the traffic of a city was divided over its PoPs, also if the recipe does not state it.
- **Names that match nothing**: with `unused_names: allow`, the steps `equipment` and `ports`
  leave out names that a row does not have. The run record lists them in `unused_names`
  of the step, and `netlab check` warns about a name that was left out in every row. See
  [Check a source before running](docs/cli.md#check-a-source-before-running).
- **BGP in placements**: `placement` and `max_scale` questions, and gates of planned work, are
  answered for domains with `routing: bgp`, with the routes on which the network settles
  after each failure. They need no timers. Without meshes, 0.11.0 refused these
  questions. If the outcome can depend on earlier failures, the case has no result
  and work whose gate needs it cannot start. Backbone planes with different AS
  numbers can share traffic between two sites and stand in for each other.
  With `ebgp_export: own` on the sites, no site carries traffic from one plane
  to another. Planes or sites can also share an AS number. Sites that share
  one can reach each other with `allowas_in: 1`. The Model page shows both fields in the card
  of a node that runs BGP and among the first fields of its record, as **eBGP export** and
  **Allowas-in**. See [Two sites over parallel backbone
  planes](docs/patterns.md#two-sites-over-parallel-backbone-planes).
- **A route refused for its AS number**: `netlab check`, `netlab run` and the workspace warn
  if a node that a demand needs has no route under BGP because the AS paths it hears have its
  own number. The [warning](docs/python.md#check-quantities) names the node, the neighbour,
  the destination and the path.
- **Whole numbers of 16 digits and more**: a field of the Model page takes such a number only
  if it can write it digit for digit. Otherwise it says to write the number in the YAML.
- **Drains by a longer AS path**: `as_path_prepend` also moves the traffic of
  `centralized_te` meshes, in placements and over time.
- **Modelling patterns**: a [page](docs/patterns.md) with complete models for a service
  at two sites, a service that needs a data centre, the operators' access during an outage,
  and parallel backbone planes.

#### Studies and comparisons

- **`netlab diff`**: compares two result directories or two run records after an edit.
  It says which inputs changed, matches the rows and gives the change in each answer, or
  the reason why two answers cannot be subtracted. `largest.convergence` is the longest
  time from an event until routes stop changing, as the Results page has it. In Python
  it is `diff`, and `netlab.views.compared_failures` sets each failure of a run beside
  the same failure of another. See [Compare two runs after an
  edit](docs/cli.md#compare-two-runs-after-an-edit).
- **What extra capacity buys**: `run`, `compare` and the Study screen give the added
  CAPEX of a variant, the scale and mean delivery that it adds, and the price of each
  unit. A variant without a price says why. See
  [What extra capacity buys](docs/studies.md#what-extra-capacity-buys).
- **Study metrics for work**: `maintenance`, `health`, `campaigns` and `finish_by`
  compare variants. Name the plan, policy, campaign or field if the question has
  several. Use [`maintenance.max_concurrent`](metrics.md#simultaneous-maintenance-tasks)
  to compare how many tasks each plan runs at once at its peak.
- **Reuse of answers**: `run_jobs(previous=…)` takes over checked answers after a change of
  component prices or power, if the prepared model and the installed packages give the
  questions the same inputs.

#### Runs over time

- **Failure of a static answer over time**: **Simulate** follows one failure of a
  placement, or all of them, through detection, new routes and their installation. In Python
  `failure_over_time` prepares the question, for one failure or for all of the placement,
  and `check_failure_over_time` checks it in NetLab-Sim before the model is saved and
  counts the failures that it has passed. A refusal names the failure that led to it
  when there is one, and preparation explains how to choose failures or fix a
  demand selection. See
  [follow a static failure over time](docs/time_runs.md#follow-a-static-failure-over-time).
- **Fullest link over time**: a run keeps the link direction with the highest utilization
  in each interval, without the loads of all links. Read it as `TimeRun.fullest`.
  A selection of your own asks for it with `TimeSelection(fullest=True)`. See [Read the
  results in Python](docs/time_runs.md#read-the-results-in-python).
- **Steps of the recovery**: with `TimeSelection(recovery=True)` a record keeps the changes
  to forwarding tables and the steps that led to them. Python reads from it the table of a
  node at an instant, and the traffic and loss before and after each convergence.
- **Maintenance, health and automation**: the answer has a schedule of
  the work, with what each task waited for. It says when groups were unhealthy and
  what automation drained, and the workspace shows this on one time axis with the lost
  traffic. See [Follow work, health and
  automation](docs/time_runs.md#follow-work-health-and-automation).
- **Staged releases**: the answer gives the stages of each campaign, the targets it
  affected, how it ended and how many targets had each value over time. This covers
  software versions, link capacity and any other field that a campaign sets. See
  [Follow a release in stages](docs/time_runs.md#follow-a-release-in-stages).
- **Deadline of the work**: with `finish_by`, the answer says whether all work ended
  in time, how late it was and in what share of the runs. See
  [Ask whether the work ends in time](docs/time_runs.md#ask-whether-the-work-ends-in-time).
- **Demand that changes with time**: time runs follow it, and a `gate` checks each
  moment with its own demand, so work that would lose traffic by day waits for the
  night. `netlab run` leaves out the questions that only a gate can ask, and says so.

#### Workspace

- **Model**: draw a network on a map or as a diagram, paste a list of links in CSV, text
  or GML, or generate one in steps. Every part of a model can be edited from its outline,
  the drawing, one page with all settings or the text, and each change keeps the comments
  and the order of the file. A network that you draw, paste or generate starts with
  `admission: none`. Undo takes back an edit together with the bindings of the metrics
  that it changed. See [Make a model of your own](ui/README.md#make-a-model-of-your-own).
- **Copies and families**: if an edit or a deletion can concern several copies, the page
  asks which ones and says how many nodes or links each choice changes, with the lines of
  the demands and failures that it affects. A change of the AS or the eBGP export of one
  member of a family, or of one copy of a blueprint, is written for that node. What the
  file says of the others stays as it is written, so a variable there, such as `asn: $as`,
  still changes them in a study. A rule that also reaches other nodes, such as one on
  `'**'`, is not taken apart. The page names its line and file and tells what to write
  instead.
- **Check of a draft**: the page checks a model while you edit it, dims the earlier
  drawing and shows the elapsed time. It lists the variants of a study before it builds
  them, builds the first 40 rows and the one that you look at, and marks those that it
  refuses. **Run** can be pressed during the check and starts after it. Pressing it again,
  an edit or an error cancels it. An error in another file names that file and opens it at
  the line.
- **Metrics of a study**: **Metrics** offers readings and bindings from the check of the
  variant on the screen, to apply one by one or together. If the variants select different
  things under one name, the page shows which variant differs. Without metrics, Study
  compares its default readings.
- **Map from Census data**: the step `geography_from_census` has all its settings on the
  Model page. **Never these cities** leaves out cities by name, for example one that no
  connected road reaches. **Build the map** shows the step that it has reached and can be
  stopped, and later checks use the map until its settings change. The [workspace
  limits](ui/README.md#limits) cover draft builds and builds during a run. If the
  packages of `netlab[geography]` are missing, the page gives the command that
  installs them.
- **Results** opens with the newest results of the open model and lists the earlier ones. It
  has a tab for each kind of failure, with the greatest loss after and during convergence
  and the failures by the traffic that they lose. Broken limits stand above, and **All
  answers** has every answer as `netlab run` prints it. A question with drawn demand lists
  its draws. For a plan, the page lists the rows with their states. **Compare with** sets
  another run of the model, or a run of another model, beside the figures and the failures,
  and says why two readings have no difference. If runs stopped early or did not record the
  loss, a number says **at least**, and the page counts the failures that it leaves out.
- **Case** shows a failure before, during and after convergence, with the paths of a
  demand and the forwarding table of a node at any recorded time. It says why traffic is
  lost, which limits the case breaks, how much the failure counts and which others lose as
  much, and finds any object of the network. The network without failures opens at the
  largest scale of a `max_scale` question, with the links that hold it. A `max_scale`
  failure opens at the scale found with that failure. A saved address for the moment
  before the failure opens the same state. When a demand needs several simultaneous
  forwarding updates to recover, each of those routers counts it. Loss stands beside that
  of the same network at the same time without the failure, with the outages and works of
  the question. For a tunnel, **FIB updates** and **Path** show the wait for the
  controller, its computation and installation from the cycle recorded at that router. The
  steps show the part of each interval that falls within the selected period. Loss during
  a controller cycle counts before convergence. The period starts at the latest network
  event that was new to the cycle, and an event during its computation or installation
  joins the same period.
- **Simulate** follows one failure over time from its page, or all failures of a question
  from Results. It asks for the times that the model lacks, says of each value whether it
  is an example, from the model or entered, and lists the lines of the file that will
  change before it saves them. Above the lines it names every setting that changes besides
  the times, such as the admission of a domain, with the reason in a tooltip. The comparison is
  with the saved file, so it also names earlier changes that are not saved yet. When all the shortest-path timings are known,
  it shows a convergence upper bound even if the timings differ by router.
  Undo restores the text.
- **Run** shows the lost traffic of a run over time above the times when each element was
  down, and divides it by failed element, work, node, AS or demand for the chosen interval,
  also as CSV. The events can be sorted by their loss during and after convergence, their
  convergence time and their lost volume. A run with planned maintenance shows the work on the same
  time axis, with a legend for the work shown and a finish deadline across the work rows.
  At a chosen moment, it shows the traffic of each node and colors links by their recorded
  loads. Select a time range to focus on it and clear it with the cross beside the range.
  Maintenance has the stages,
  what the work waited for and the traffic that each work lost, and the page of an event has
  the works of its convergence period. Several runs are listed by the volume that they lost.
- **Study** can show the runs of one seed on every tab, draw single seeds in Distribution
  and choose one of several questions. A plan without metrics shows what each run delivers
  and loses. Cases names parallel links separately and exports the exact failed elements
  and effects in a JSON column. Cases and Demands CSV keep the same headings and units
  when a search narrows the rows. A study over time compares the greatest losses during
  and after convergence, how many failures caused each and the ranked loss across the
  cases. The loss after convergence is that of the placement of the same failure if the
  run has one, as on **Case**. The lost volume chart and its CSV give lower and upper
  bounds on the share of cases at or below each volume when runs stop early or some
  volumes are missing. Each variant has its own area on a common scale. Numeric bounds
  round down for a proven minimum and up for a possible maximum.
- **Studies with several axes**: if you compare the variants of one axis and the study also
  varies another, such as the traffic, each number of a single run names the run by the
  coordinates that differ, such as `cut one · load high · seed 2`. This holds for the
  readings in Overview, the largest losses, the equipment, the runs that are left out and
  the CSV of Cases, Demands and Equipment. A case or a run opened from Study or Tables also
  names its variant under the title. A draw count says how many runs of the variant it has,
  such as `3 of 4 runs`, until all of them have answered. See [Compare variants in a
  study](ui/README.md#compare-variants-in-a-study).
- **Two studies side by side**: **Compare with** sets a second study beside the first. It
  says what differs between the networks and gives a difference where the questions, the
  seeds and the traffic are the same, or else the reason why there is none. In a large study
  the readings of the first come before those of the second, and what differs between the
  networks fills in as the records are read. See [See what a change of the network
  gives](ui/README.md#see-what-a-change-of-the-network-gives).
- **Results and their model**: the pages of a result name the model that was run and can
  run it again. NetLab checks the original text against the file digest and saves
  it in the run for a single model or in the plan for a file that declares a study.
  **Use the model of this run** in the file menu
  copies it into the editor, where Undo takes it back, and a study with several sources
  offers a choice of row. The pages then also show which values of the model differ from
  the file on disk. Results, Study and Case show which input files have changed since
  the calculation. The file menu gives the source and the save time of each result.
- **Tables** pages through large studies, sets any axis of the study as columns and says
  how each total was calculated and which readings or records are missing. **Link loads** has
  the traffic and the open capacity of each direction in each case. Tables and their CSV
  order a number in a name as a number, so case 2 stands before case 10.
- **Demand losses**: Study and Tables mark the largest loss as a lower bound when cases
  lack answers. Tables shows how many cases answered and gives the coverage of the average.
  CSV reports completeness alongside the largest and average losses.
- **Partial link failures**: a line that stands for several links says on the map how many of
  them have failed, such as `1 of 2 failed`, if there is room between the nodes and their
  names. The tooltip and the card of the line always say it.
- **Large networks**: Case and Run show their numbers before the drawing. A network that is
  too large to draw has a table in its place, and **Draw anyway** draws it.
- **Keyboard**: Model, Results, Case, Run and Study can be used without a mouse. **Skip to the map**
  is the first control of a page with a map, and an enlarged map moves to the mark that Tab
  reaches. A card opened with Enter gets the focus, and Escape gives it back to the row or
  the line that opened it. In a table of Study `Tab` goes from row to row, and `←` and `→`
  go through the values of a row.

#### Python

- `ReadingGap.view()` uses the same states as screen readings and keeps the reason supplied by the run.
  Missing loads, unavailable tables and comparisons also give their state and explanation.
- **Missing readings on screens**: the Study, Tables and Case views give a short
  `state` and an explanatory `message` for missing readings. The `reason` code
  identifies the cause, and partial readings can give each omission and its count.
- **Readings of which some are unknown**: `combine_readings` makes a largest value, a sum,
  a count or a mean of several `PartReading`, and says [whether it is only a lower
  bound](docs/python.md#combine-readings-when-some-are-unknown), how many readings it
  rests on and why the others are missing. `TimeRun.gap` has the reason and the covered time of a
  run that stopped early. `netlab run`, `inspect` and `diff` also say which
  numbers are only lower bounds.
- **Where the traffic is lost**: `losses` divides the loss of a placement among the failed
  elements, the failure rules, the demands, the reasons, the ends of the traffic or their AS
  numbers. Everything that takes part has the whole loss, with the part that it has alone
  beside it. `Case.cause_weights` gives the exact weight of each combination of causes
  behind a case. See [Divide the loss among failures and
  traffic](docs/python.md#divide-the-loss-among-failures-and-traffic).
- **Loss of a run over time**: `losses` also divides the loss of a `TimeRun`, or of a window
  in it, by traffic, failure, convergence period or operation. With `by="operation"` the
  rows are maintenance work, drains, their ends and the actions of health policies. While
  routes are rebuilt after an event, only what changed the network takes part, unless
  traffic was already lost before the event. See [Divide the loss among failures and
  work](docs/time_runs.md#divide-the-loss-among-failures-and-work).
- **Failures of a run**: `RunExplorer.failures`, `failure` and `failure_moment` list the
  failures with the loss during and after convergence, and give the loads, the paths and the
  forwarding table of a node at any time of one failure. The value of a reading has
  `exact`, `approx` and `unit`. What a run did not record is `None`. `failure_demands`,
  `record_links`, `record_map` and `record_status` read large records in parts. See [List
  failures](docs/python.md#list-failures-and-follow-one-over-time).
- **Records of a folder**: `read_header` gives the row, the status and the model file of a
  record without reading its answers, in the same short time for a record of any size. See
  [List the records of a folder](docs/python.md#list-the-records-of-a-folder).
- **Results of `compare`**: `metrics` has the median, all points and the paired effect of
  each variant, and says which points are left out and why. `compare` also takes the rows of
  a study plan under another report, for example with another baseline, and marks the result
  `post_hoc`. `netlab.metrics.catalog` lists the readings with their labels and the
  direction that is better. See [Read the result](docs/studies.md#read-the-result).
- **Readings of an answer**: `netlab.answer_readings` reads the main quantities of any
  answer, such as the traffic delivered and lost in the worst case, without metrics. See
  [The readings of a question](docs/python.md#the-readings-of-a-question).
- **Variants side by side**: `netlab.views.variants_view` gives the medians and effects of
  `compare`, the curve of the available bandwidth and the loss by failed elements for each
  variant of a study, for all seeds or one. It can [set a second study beside the
  first](docs/python.md#set-a-second-study-beside-the-first). On the command line it is
  [`netlab screens variants`](docs/cli.md#export-the-study-tables-and-cases). Give the records
  of the second study with `--other-runs` and its plan, if you have it, with `--other-plan`.
- **Studies with missing records**: `read_study` checks a saved study and keeps missing,
  foreign and damaged rows with their reasons, and `compare` uses the pairs that there are.
  `study_changes` compares the saved rows and settings of a study with its current file.
- **Refused records**: `read_run` and `read_header` set `RecordError.issue["rule"]`
  to `not-a-record` for an empty file or an unrecognized format, including another
  schema, and to `record-damaged` for damage to a [run record](docs/python.md#run-model-jobs-in-python).
- **Cached views**: `run_jobs(keep_screens=True)` saves the Study view and the first
  page of each record in the workspace cache as the workers finish.
- **Report of a running study**: the `published` event of `run_jobs` has the `report` of
  the study with the questions that its metrics read. `compare_report_selections` checks
  two resolved selections and locates a mismatch in the study source.
- **Selections**: `netlab.views.selection_counts` gives the number of elements that the
  selections of domains, demands, failures, questions and health policies take, and
  `attribute_value_counts` the texts and flags in the attributes of a network with their
  frequencies. See [Inspect a prepared
  topology](docs/python.md#inspect-a-prepared-topology).
- **Recipe preview**: `preview` can build through a selected step, reuse completed steps,
  report progress and cancel a running build. See [Build a recipe prefix and resume
  it](docs/python.md#build-a-recipe-prefix-and-resume-it).
  Its `places` tells the file and the line of what each `add` step wrote.
- **Loads of a case**: `case.open_capacities` has the capacity left in each link direction,
  under the keys of `case.loads`, and `case.fullest` the fullest direction with capacity
  and how many others are as full. Every case of a placement keeps it, also without its
  loads. See [link loads in a record](docs/cli.md#link-loads-in-a-record) for the
  cases whose loads are kept and how `Run.loads_of` reads them. `case.removed`
  has what the case takes from the network.
- **Cables**: `cable_routes` suggests ways over laid cables between two places, with the
  cables that they share and the evidence for their length. `Topology.wires_partly_over`
  selects the links with only some circuits over a cable, and
  `netlab.views.short_elements` the cables that are shorter than the distance between
  their ends.
- **Drawings**: `topology_view` also takes a model or a case, and adds domains, units,
  source places and `data_sources`, the credits that the map of the model states in
  `attrs.data_source`. The maps of `netlab ui` show them. See [Role, tier and geographic
  location](docs/python.md#role-tier-and-geographic-location). `netlab.views.world_outline` gives the land and the states that NetLab draws
  under a network. See [The network by
  site](docs/python.md#the-network-by-site).

### Fixed

- **Start of `netlab ui`**: the workspace opens at once where DNS is slow. It asked for the
  name of its own address and could wait half a minute for the answer.
- **Lines in refusals of a recipe**: a step that changes or removes something ends what is
  known of its line. Before, a later `add` step that was refused could name the line of a
  value that was no longer in the model, or of another rule. The refusal names the step
  that wrote the value last.
- **Failure domain for one wire**. A domain can name a single wire with
  `links: {link: ab, from: a, to: b}`. When the domain fails, both directions
  of that wire go down. Rebuild affected prepared models from source and rerun
  their studies, since earlier answers could have omitted the failure case.
- **Ratio to a baseline**: the ratio of a variant rests on its own pairs of runs. There is
  none if the baseline is zero and the variant is not.
- **Maximum scale without a limit**: if nothing limits the scale of a case, the answer
  says so in place of a number, and its cell in a CSV stays empty.
- **Python imports**: `import netlab` loads the job runner only when a program uses it.
- **Long exact fractions**: numbers whose exact fraction has thousands of digits stopped
  Python and the screens with an error. Text now rounds them, and `--json` has the whole
  fraction.
- **Many drawn failures**: large samples of failures with `probability` or `weight_by` are
  prepared faster. The draws stay the same, with a rare exception for `weight_by`: a draw can
  change if floating-point numbers cannot tell which of two elements comes first, or if a
  weight is below 1e-307.
- **Healthy network in a study**: if a failure set could cut something that no link
  uses, such as an empty duct, `alpha_star`, `delivered`, `bac` and `cost_power`
  were `not established`, and a comparison had no healthy load.
- **Replay of a table recorded under a failure or drain**: such a replay was taken for
  the healthy network and read `healthy 0 of 10 Gb/s`. The summary now reads
  `worst 0 (lost 100%)`, `inspect` names what is out of service, and reports no longer
  use the replay as the healthy reference. The screens say `Cause not recorded` and give
  only the total, because a table does not tell the loss without a path from the loss for
  lack of capacity.
- **Failures without an answer**: if none of the cases with a failure could be calculated,
  the summary gave the healthy delivery and only the reason why there is no BAC. It now
  also says `0 of 2 cases answered`.
- **Loads of a scale search in Python**: `netlab.run` with `StaticSelection(loads=True)`
  left out the loads of a `max_scale` question. They are now those at the largest scale
  found.
- **`netlab run --loads`**: the option failed for a study with metrics. For other runs it
  left out the delivery over time, so the Case screen had no loss on its time axis. As
  before, the option needs a time question, and the refusal now says so.
- **Messages that name the option**: `inspect` with `--case` or `--timeline` on a question of
  the other kind says which option to change. `--max-rows 0` is refused before the run.
- **Medians on the Study screen**: if a variant had no reading for a seed or a load,
  each median used the points of its own variant, so the variants were compared on
  different points. They now use the points that all variants have, as the text of a
  study does, and the screen says how many it left out.
- **Variants with one label**: the number `20`, `20.0` and the text `"20"` in one axis
  shared a name, and links from Study to Tables opened the wrong rows or none.
- **Links with one entry**: the Case screen failed if a failed link is one of several that
  one entry declares and the record also has a static question.
- **Random failures in the list of runs**: a run whose links failed only after its
  start was shown as `No failure`.
- **Name of a CSV file**: the table of runs that a study over time opens with was saved as
  `cases.csv`.
- **Median of a time**: the table of a study dropped the fraction, so 270000.2 s read
  `270000`.
- **Place of a refusal in a study**: a missing field was reported at `<records#1>` in
  place of the file, line and column. If several questions match, the refusal names the
  field that selects one, such as `study: {placement: ...}`.
- **Unit of site capacities**: the map left it out if the model states no unit of rate.
- **Warnings in Python**: `Run.warnings` of `netlab.run` was empty for link ends without a
  pair, which a saved run reported.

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
- **Local workspace**: **BREAKING** The study, its tables and the [case](https://github.com/networmix/NetLab/blob/v0.10.0/ui/README.md#inspect-a-saved-run) replace the **Case**, **Results**, **Timeline** and **Compare** views, **Copy focus** and **Restore focus**. The editor draws a draft as the case does, in place of the **Logical**, **Physical**, **Isometric** and **Network by site** drawings, pinned objects and the neighborhood view. A [link](https://github.com/networmix/NetLab/blob/v0.10.0/ui/README.md#share-what-you-see) holds what a screen shows. Opening a record shows its study. Check a plan and its original inputs with `netlab compare`.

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
- **Local workspace**: [**Results**](https://github.com/networmix/NetLab/blob/v0.9.0/ui/README.md#inspect-a-saved-run) shows the summary that `netlab inspect` prints and opens each case or time run it names.
- **Local workspace**: **Case explorer** lists [every case with its delivery](https://github.com/networmix/NetLab/blob/v0.9.0/ui/README.md#inspect-a-saved-run), the greatest loss first, and orders the whole question before it splits the list into pages. A question opens on the first case of the list. **BREAKING** `RunExplorer.case_rows` gives the same pages in Python and replaces `RunExplorer.cases`.
- **Local workspace**: **Network by site** in **Case explorer** draws the [whole network](https://github.com/networmix/NetLab/blob/v0.9.0/ui/README.md#inspect-a-saved-run) with what the case took down, which demands lost traffic and why, and how much was lost on the way to each city. If places have coordinates, the network stands on an outline of the world, links follow their physical routes, and junctions are placed from lengths. **Network** has the same map. `RunExplorer.sites` gives it in Python.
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
- **Local workspace**: [Run `netlab ui`](https://github.com/networmix/NetLab/blob/v0.8.0/ui/README.md#install-and-open) after installing NetLab to edit example or project models, see source diagnostics, and preview topology changes before saving and starting a run. Explore linked cases and timelines, control batches, and reopen study comparisons.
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
