# Check, run and inspect models from the command line

| Command | Purpose |
|---|---|
| `netlab check` | Validate a model, a recipe or a study without solving it |
| `netlab run`, `netlab build` | Answer the questions of a model and save the records |
| `netlab inspect` | Print a saved record, one of its questions or a single case |
| `netlab diff` | Show what changed between two results |
| `netlab compare` | Compare the rows of a study with its saved plan |
| `netlab screens` | Export the data behind the Study overview, charts, tables or case view |
| `netlab ui` | Open the [local workspace](#open-the-local-workspace) |

The commands print text for people. With `--json`, all of them except `ui` print [one
JSON object](#published-records-and-exit-codes) instead. Put `-v` before the command to
enable debug logging. It overrides `NETLAB_LOG_LEVEL`. The examples on this page use
the [models of the tests](../tests/data/README.md), so run them from the NetLab source
tree with the [development environment](development.md) active.

## Check a source before running

`netlab check FILE` validates a model and lists its questions, for example `netlab check
tests/data/models/placement_diamond.yaml`. It solves nothing and writes no record. For a
[study file](study_file.md) it checks every row. If the file has a recipe, it runs the
build steps, and `--deadline SECONDS` limits the build of each row. Pass
[`--input`](#limit-the-files-that-a-recipe-reads) for each other file it reads.
Warnings about the model go to stderr, along with a warning for each name that
a step with `unused_names: allow` left out in every row, such as a misspelt role
in the `platforms` of `equipment`.

When a declared failure can cut a physical carrier, checking the model warns
about links without a `via` whose node locations match opposite ends of that carrier.
For a chain written with `segments`, it uses the outer segment ends. A node location
matches a carrier end when they name the same place or one is inside the other.
It gives one warning with the number of links and up to three examples. Write the
actual carrier in `via` so its cuts reach the link.

With `--json` each row has its `warnings` and its full `topology`, as Python's
`topology_view(topology(model))` gives it. Names left out in every row are listed in
`unused_names`, each with its `step`, `option`, `name` and `message`. For a limited part of a large network, use
[`preview_topology_view`](python.md#inspect-a-prepared-topology) in Python.

## Run authored models

`netlab run MODEL_OR_DIR` answers the questions of one model or of every model in a
directory. From a directory it takes the `.yaml`, `.yml` and `.json` files that lie
directly in it, except records (`*.run.json`) and plans (`*.plan.json`). Keep files that
are not models in another directory, or give them another extension.

This example runs a valid model beside one with a negative link capacity:

```bash
mkdir -p build/cli/models
cp tests/data/models/placement_diamond.yaml build/cli/models/good.yaml
sed 's/ab: {ends: \[A, B\], capacity: 11}/ab: {ends: [A, B], capacity: -1}/' \
  build/cli/models/good.yaml > build/cli/models/bad.yaml
netlab run build/cli/models --question /healthy --jobs 2 --output-dir build/cli/records
```

`good.run.json` records the delivery of all 10 Gb/s, and `bad.run.json` the refusal with
the place of the negative capacity. The command reports the refused row and exits with
code 1.

### Where the results go

Without `--output-dir`, `run` and `build` create a new directory under `results/`, named
after the input with the next free number, such as `results/capacity-1`. They print its
path to stderr at the start and at the end. With `--output-dir OUT` the files go
directly into `OUT`. If one of the names is already in use there, the command stops
before it solves anything, and a record that another process writes in the meantime is
not replaced.

Each row is saved when it is finished, and the plan of a study [with the first of
them](study_plan.md#finish-an-interrupted-study). After an interruption the finished
records and the plan remain, and the directory opens as an unfinished study. A new
directory in which nothing was saved is removed.

Records can be large: twenty of 50 MB take about 1 GB. You can delete a directory of
results that you no longer need. In a directory with other files, delete only your own
records and plans.

### Choose the questions

By default NetLab selects all questions, including those inside groups. If other
questions are available, it leaves questions that need a moment in time to the
maintenance gates that ask them.
`--question SELECTOR` runs only the one that you name, with the questions that it
depends on. Repeat the option to select several. A selector must match exactly one
question in each model, such as `/healthy`, or `'**/grow'` if there is one nested
question with this name. The answers come in the order of the model. See [question
selection](python.md#select-questions).

For one model file with neither a recipe nor a study, `--seeds SEED [SEED ...]`
runs a separate row for each distinct non-negative seed, with at least one drawn
time question selected. See [repeat a drawn time question](time_runs.md#repeat-a-drawn-time-question-with-several-seeds).
For a model without a study, `--no-delivery` and `--no-recovery` omit those time
readings, which are kept by default. In a study set them in `study.time_outputs`.
`--loads` enables recording of delivery and link loads over time. It cannot be
combined with `--no-delivery`.

## Raise the row limit

NetLab-Model refuses to build a table with more rows than its default
[limit](https://github.com/networmix/NetLab-Model/blob/v0.5.0/docs/limits.md#rows-per-build),
so that a mistyped `count` does not fill the memory. If a model is meant to be larger,
pass `--max-rows N` to `run`, `build` or `check`. The refusal names this option.

The limit applies to every model and external table that the command builds, and it does
not change an answer. The record keeps it, so `inspect` and `read_run` need no option.
In a recipe it covers the starting model and the final one. TopoGen steps build their
own models under the default limit, and a refusal inside a step does not name the
option.

## Read verdicts

`run` and `build` print a summary of each model with its name, one or more lines for
each question and the path of the record. Progress and errors go to stderr, so `netlab
run ... > answer.txt` saves only the answers.

```bash
netlab run tests/data/models/failover.yaml --question under_cut \
  --question sampled_links --question margin_m3 --output-dir build/cli/records
```

```text
failover
  margin_m3      scale 1.1 (worst: case 0, no failure) · bottleneck proof: M1, out, 1 corridor
                 66 Gb/s of capacity, 66.6016 needed at 1.11
                 most excused 10 of 100 Gb/s at scale 1, case 1
  sampled_links  violated in 11 of 16 draws: max_loss 0 Gb/s · healthy 100 Gb/s · worst 10 (lost 90%), case 4 · BW@90 0.400 · BAC 0.700
                 traffic lost in 68.8% of draws, 30.0% of the offered volume · 90% of draws with positive demand deliver at least 40.0% of their demand
                 max_loss 0 Gb/s broken in 68.8% of draws
  under_cut      violated in 1 of 2 cases: max_loss 0 Gb/s · healthy 100 Gb/s · worst 70 (lost 30%), case 1 · BW@90 0.700 · BAC 0.700
                 traffic lost with chance 100%, 30.0% of the offered volume · cases with positive demand deliver at least 70.0% of it with chance 90%
                 max_loss 0 Gb/s broken with chance 100%
  build/cli/records/failover.run.json
```

The line of a placement question consists of these parts. A part that the answer does
not have is left out or replaced by the reason.

| Part | Meaning |
| --- | --- |
| `violated in 1 of 2 cases: max_loss 0 Gb/s` | The verdict of NetLab-Model, for a question with a bound, and each bound that some case breaks. |
| `healthy 100 Gb/s` | The delivery with nothing failed, or `healthy 90 of 100 Gb/s` if it is less than the offer. If a question replays a table from a network with failures, only `worst` is shown. If something is taken down on purpose while nothing has failed, the name of the work stands in place of `healthy`, as in `during work of plane[1] 100 of 160 Gb/s`. |
| `worst 70 (lost 30%), case 1` | The case with the greatest total loss among those with a positive weight, and the first one in a tie. Open it with `netlab inspect RECORD --question NAME --case 1`. |
| `no case loses traffic` | Every case with a positive weight delivers its whole offer. If a case excuses traffic, the line says `no case loses offered traffic` and how much was excused. |
| `most excused 80 of 160 Gb/s, case 1` | Traffic whose source or destination is down is [not offered and not lost](../metrics.md#loss-of-a-failed-site). Here that is 80 of the 160 Gb/s that the demands ask for. Under planned work without failures the line says `80 of 160 Gb/s excused`. Of the answered cases with positive weight, case 1 has the greatest excused rate. The first case with that rate is named in a tie. If any case with positive weight lacks an answer, the largest rate is a lower bound. |
| `BW@90 0.700` | In 90% of the cases, by weight, at least this share of the healthy delivery arrives. It is 90% of the failures that the question asks about and [not of the time](../metrics.md#shares-of-events-and-shares-of-time). |
| `BAC 0.700` | The [average share](../metrics.md#bandwidth-at-an-availability-level) over all cases, by weight. |
| `traffic lost in 68.8% of draws` | For a study with draws, how often and how much they lose. See [what the lines say](uncertain_demand.md#what-the-lines-say). |
| `traffic lost with chance 100%` | The same for a study that lists its cases, if it has several and traffic is lost or a limit broken with some chance. The chance adds up the weights of those cases, while the verdict counts all cases that were judged, with the healthy network among them. |

A question with several failure sets or maintenance states has a line for each. The
verdict counts draws if the study is drawn, and otherwise the judged cases if there is
more than one. The healthy network of a drawn study is judged too, although it is not a
draw. If it breaks a bound, or if the study has no draws, the line says so and counts
the draws separately, as in
`violated in the control (all 4 draws held): max_loss 0 Gb/s` or
`held in the healthy reference (0 draws)`. A violated bound is an answer and does not
change the exit code. [Verdicts in a model
study](../metrics.md#verdicts-in-a-model-study) has the rules.

If a question has `max_delay`, the line has the smallest share of traffic within the
limit, and with several judged cases also the case and the group of demands. The
`ny-chi-10ms` question of `tests/data/models/delay_bound.yaml` starts with

```text
  ny-chi-10ms  violated in 3 of 8 cases: max_delay 10 ms for at least 95% of ny-chi (worst: case 3, physical NYC-ATL down, physical NYC-CLE down, physical NYC-PIT down; 0 of 80 Gb/s for ny-chi within 10 ms)
```

A `loss_over_time` question needs [NetLab-Sim](time_runs.md). Its line gives the volume
lost and the start of the final stable interval:

```bash
netlab run tests/data/models/timed_loads.yaml --question timed \
  --output-dir build/cli/records
```

```text
timed_loads
  timed  lost 250 Mb, stable from 50 ms
         lost for 50 ms, at most 5 Gb/s
  build/cli/records/timed_loads.run.json
```

[Read the loss line](time_runs.md#read-the-loss-line) explains its other forms, and with
`--loads` the command also shows [where the traffic was
lost](time_runs.md#see-where-traffic-was-lost).

In Python, `summary_view` gives these numbers and `summary_text` the lines. See [the
summary of a run](python.md#read-the-summary-of-a-run).

### Maximum scale

A `max_scale` question gives the largest multiple of the demand that fits and, if
several cases are judged, the case with the least. With several failure sets it adds the
least scale of each. The `two_sets` question of `tests/data/models/backup_path.yaml`
prints:

```text
  two_sets  scale 1.12 (worst: case 1 under mb-down, link mb down)
            healthy scale 1.25 · bottleneck not established: no boundary between places rules out the next step
            nearest: M, out: 190 Gb/s of capacity allow 2.37
            at 1.25: 100 Gb/s must cross, 100 Gb/s cross
            under mb-down: scale 1.12
            under mc-down: scale 1.25
```

A search that ends at `up_to` or at the largest offer that can be represented prints
`scale at least` when it has a feasible lower bound. If it has no feasible step, it
says whether none fits at the given resolution or the offer exceeds the supported
range. A case whose search finds no upper limit sets no limit on the question.
If the case leaves no demand, the diagnosis says so. If all judged cases have no
upper limit and the question has no `up_to`, the command reports a refusal and exits
with code 1.

A failed site takes its own demand with it, so the case has less to carry and can hold a
larger scale. The answer then names the case that excuses the most, as in
`most excused 80 of 120 Gb/s at scale 1, case 1`. Both rates are those that the model
asks for, before the scale multiplies them. The case tables and their CSV have the
excused rate of every case in the `excused` column, also at a scale of 1.

### What holds the maximum scale

The line of a `max_scale` question can name a `bottleneck proof` for the network with
nothing failed or drained. It names a group of places whose links cannot carry what has
to cross them at the next step of the search. The search can stop at a sufficient proof.
Several boundaries can prove the same limit and may need attention before capacity can
grow. The places are the cities on the map or the sites that belong to none. A corridor
is all links between two places.

| Part | Meaning |
| --- | --- |
| `bottleneck proof: M1, out, 1 corridor` | The place `M1` and the direction. Two places are both named, as in `A and D`, and a larger group by its place with the most capacity across the boundary, as in `Denver Aurora and 8 more places`. The smaller side of the boundary is named: out of it is into the rest. |
| `66 Gb/s of capacity, 66.6016 needed at 1.11` | Traffic whose sources are all inside and whose destinations are all outside, or the reverse for `in`, needs more than the links carry. Both numbers are whole units of the answer's `quantum`, rounded as in a placement. With this quantum no routing delivers all of it, so a change of routing cannot help. |
| `bottleneck not established` | The search found no proof and could not rule one out within its work or numerical limits. |
| `no boundary between places rules out the next step` | No group of places has to send or receive more than its links to the others carry, so the limit has another cause. The search does not name it. It can be the rules of the paths, the way traffic is placed, several corridors together or links inside a place. |
| `nearest: M, out: 190 Gb/s of capacity allow 2.37` | The boundary found that is closest to its limit, and the last step of the search that it allows. Among the boundaries found that first fall short at the same step, NetLab chooses the one with the smallest capacity as a share of the traffic that must cross it at that step. Something else stops the network before it, such as the split over equal paths. |
| `at 1.25: 100 Gb/s must cross, 100 Gb/s cross` | What has to cross the nearest boundary at the scale that fits, and the recorded load over it. Traffic that only passes through can make the second number larger. |

A search that ends at `up_to` or fits every multiple names no bottleneck.

## Build and run generated models

A model can have a `recipe` whose steps generate a part of it, and a `study` that varies
its values. [A study in one file](study_file.md) describes both sections. `netlab run`,
`netlab build` and `netlab check` accept the same files. `build` uses the default
question selection and can save the finished model with `--save-model`. To select questions,
repeat drawn time questions with different seeds, or set which time readings to save
from the command line, use `run`.

This example copies a model of the tests and adds a step that reads the geography of a
metro from a file. Paths in a recipe are relative to the file with the recipe.

```bash
mkdir -p build/cli/recipes
cat > build/cli/recipes/metro.yaml <<'YAML'
physical: {A: {attrs.kind: metro}}
YAML
cp tests/data/models/placement_diamond.yaml build/cli/recipes/metro.yml
cat >> build/cli/recipes/metro.yml <<'YAML'
recipe:
  - geography: {file: metro.yaml}
YAML
netlab build build/cli/recipes/metro.yml --deadline 15 --output-dir build/cli/records
```

`build/cli/records/metro.run.json` contains the finished model, the step and the digest
of the file that it read. The step adds metro A and does not change the delivery of
`healthy`, as you can check in Python:

```python
from pathlib import Path

from netlab import read_run

metro = read_run(Path("build/cli/records/metro.run.json"))
(healthy,) = metro["healthy"].cases
delivery = healthy.delivered["d"]
print(f"{delivery.amount} {delivery.unit}")  # 10 Gb/s
```

The available steps are `add`, `geography`, `geography_from_census`, `sites`,
`site_links`, `traffic`, `sizing`, `augment`, `ports`, `wiring` and `equipment`. To use
steps of your own, see [Compose recipe steps](python.md#compose-recipe-steps).
To generate geography from Census data or traffic with `gravity` or `random_hose`,
install [`'netlab[geography]'`](../README.md#install).
Reading saved geography needs only the base installation.

### Save the built model

`--save-model FILE` also writes the finished model as `.json`, `.yaml` or `.yml`, for
`netlab run` or NetLab-Model's `read_model`. It needs a file with a single row. The
option never replaces a file. If `FILE` exists, the command stops with code 2 before the
build. If it appears during the build, that file is kept and the exit code is 1. Nothing
is written if the build fails.

### Limit the files that a recipe reads

`check` reads the file that you name and nothing else. Add `--input PATH` for every
other file that the model or its steps read, which in the example above is `--input
build/cli/recipes/metro.yaml`. `run` and `build` trust the recipe and let it read any
file, unless you give at least one `--input`. They then apply the same limit as `check`.

### The comparison table of a study

If the study names a `baseline`, `run` and `build` print the same table as [`netlab
compare`](#inspect-and-compare-saved-results), and the SHA-256 of the plan with which
you can repeat it. The comparison is descriptive unless the file declares claims.

The table appears even if some rows or questions were refused. The command still reports
them and exits with code 1. There is no table if the study was interrupted or if no row
was completed. If the comparison itself fails, `run` prints the answers that it can
read, the path of the plan and the error, and names any record that it cannot open
again. Without another error the exit code is then 2. In a directory, the other studies
still run.

A refused row leaves gaps. If a metric has one, the table shows for each metric how many
of the planned pairs have a difference and how many points the medians share. For
example, with the baseline measured at seeds 1 and 2 and the variant at seeds 2 and 3,
both medians use only seed 2. A variant without any reading shows `none` and does not
affect the points of the others. If the other variants have no point in common, no
median is shown. The load without failures covers all rows that a variant has, with a
count such as `(2 of 3)` if some are missing. The table does not rank the variants.

In JSON, each entry of `data.summary.metrics` has `pairs`, with the numbers `usable` and
`planned`, and `common_points`. The `count` of a variant is its number of values before
the points are matched. `data.comparison.pairs` has the individual differences and the
reasons for missing ones. For a directory, the same fields are in each entry of
`data.studies`.

## Compare two runs after an edit

`netlab diff` shows how the answers changed between two runs. To try it, copy
[`capacity.yaml`](examples/study/capacity.yaml) to an empty directory, run `netlab run
capacity.yaml`, change `demands.d.rate` from 12 to 16 and run it again. The second run
suggests the first of these commands:

```sh
netlab diff results/capacity-1 results/capacity-2
netlab diff results/capacity-1 results/capacity-2 --json
```

In the 8 and 10 Gb/s rows the link was already full, so each loses the additional
4 Gb/s. In the 16 Gb/s row all the additional traffic arrives. The report gives the
values before and after and, for comparable values, their difference.

You can also compare two records, for example two rows of one study:

```sh
netlab diff results/capacity-1/capacity-1.run.json results/capacity-1/capacity-3.run.json
```

`diff` reads the saved records and plans. It does not open the original inputs and
solves nothing. For the claims of one study use [`compare`](study_plan.md).

### What is paired

If each directory has the results of one source file, the two are compared whatever
their names are. With several sources, files with the same name are paired. Rows are
paired if all their coordinates are equal, including a seed, and questions by address,
type, failure study and maintenance state. Rows without a partner are listed.

The records must lie directly in the directory. `diff` checks them against the plan, and
refuses the comparison if a planned record is missing or replaced, if two rows have the
same coordinates, if a record is a link, or if the rows of a source come from different
versions of it. A record of the same source that its plan does not have, for example one
left from a larger grid, is refused by name. For a study without its plan the report
says `plan missing, expected count unknown` and compares the rows that are there. For an
unfinished study it says `unfinished, 1 of 3 records`.

### What the report shows

An edit that all rows share is listed once. For a generated model, the report compares
the starting model and the steps of the recipe if a plan has them, and otherwise says
what is missing. A file that a step reads appears with its name and digest. If a package
has changed, or its build is not known, a warning says that the cause of a difference is
uncertain.

The first lines give the changes in equipment, price, scale and healthy offer, the mean
and the worst loss, the verdicts and the largest changes in loss by demand. The loss by
demand can change even if the total does not, for example after a change of priority. In
a failure study it is the mean over the cases by their weights. Without failures it is
that of the healthy network, or the mean over the draws if the demand is drawn. Each
answer lists up to three cases, those with the largest change in loss or flow, and
`--json` gives all of them.

If a run stopped early, or a case has no answer, the largest loss is known only among the
others. The report then writes `at least 275 Mb`, and `unavailable` if all that is known
is 0. After the reason why there is no difference, the line gives for `before`, `after`
or `both` what makes the number a bound: how many runs stopped, and at what time, that
routes still changed at the end of the run, or that the run did not record its routing
changes. Of the worst case only the bound is given: what else the worst answered case
delivered can differ from it.

### When there is no difference

If two numbers do not answer the same question, the report shows both and gives the
reason why it does not subtract them:

- Shares of a loss need the same offer. `BAC` and `BW@X` need the same
  delivery without failures. All of them also need the same demand matrix, because equal
  totals can hide traffic that moved to another destination. That is what each flow offered after groups are
  opened and amounts are rounded to `resolution`, and in a time question at each change
  of the demand. If the traffic is the same and the runs only used different quanta, as
  with `resolution: auto`, the difference stays, and a note gives both quanta and how
  much traffic went to other pairs. A quantum also rounds the capacities and how a flow
  divides over its paths, so a part of the difference can come from it even if that is 0.
- A maximum scale needs the same search grid and the same demand matrix, with the groups
  of each demand in the same order. The first groups get what is left over when an amount
  is divided, so at some scales another order offers other traffic.
- A time question needs the same horizon, `quiet_time`, `finish_by` and
  `controller_phase`. The answer as a whole needs all runs of both records complete, a
  case only its own two.
- If the demand is drawn, draws are paired by their number. A single draw needs the same
  demand and the same failures in both runs. A mean needs the same demand in all draws
  and the same number of draws.
- The failures must be the same on the equipment that both runs have, as described
  below.

For the failures to be the same, both runs need the same selection in `failures` and
`random_failures`, and the same targets, effects and intervals in `outages`. An added
line in a trunk does not matter if the outage cuts the whole trunk. The elements that
fail together with a failed one must also be the same, whether through a domain, a chain
of segments or a conduit whose carriers have all failed. Again only the equipment of
both runs counts, so a new line in a domain of all lines is no obstacle. A new carrier
in a conduit is one, unless the study fails a single element at a time and nothing else
fails in the run. Otherwise the older carriers could fail together and take down the
conduit in one run only. A change to the sets that a policy names, or an element that
moves from one set to another, is a change of the failure law.

Failures that follow the values of a campaign are compared by their effect: which
elements each value breaks, which of them one draw decides together, the probabilities,
the effect, the start and the duration. Names and the order of failure sets do not
matter, and neither do another plan, stage, patience or rollback. If the campaigns of
the two runs reach different elements or set different values, NetLab asks both models
what would fail at all of them, and subtracts if the answers and the failure domains of
these elements agree. It does not if a set with `any` picks among different elements in
the two runs, or if a model refuses the question. Sets with `any` and modes must also be
written in the same way, because NetLab does not recognize equal probabilities in
another form.

### Before you explain a difference

A difference between two samples of failures can come from the draws and not from the
design. The report warns if the elements that can fail, the observed weights,
`time_to_failure` or `time_to_repair` have changed. The last two matter even if nothing
failed in the run. The weight of a sampled case is its share of the draws, so a change
of the weights alone does not show that the failure law is different.

An equal seed does not make the failures equal. With `weight_by: capacity`, for example,
a larger link is also picked more often. Look at the law, the seed and the number of
draws, which the report gives for each run. Repeat the comparison with other seeds under
equal demand and failures before you attribute a difference to the design.

Traffic from or to a failed site can be [excused from the offer](../metrics.md#loss-of-a-failed-site)
and still lower `BW@90` and `BAC`. For example, a site sends 80 Gb/s to each of two
others. When one of them fails, the other still gets its full 80 Gb/s, and the line says
`healthy 160 Gb/s · no case loses offered traffic · most excused 80 of 160 Gb/s, case 1 · BW@90 0.500 · BAC 0.500`.

## Inspect and compare saved results

A placement delay limit can have a proved range of rates in time. For
example, `96 to 97 of 98 Gb/s within 4 ms` gives both ends of the count.
`netlab inspect --question NAME --case N` displays the proved range for
the selected case. The Cases table and its CSV give the reading under
**In time**. The Case screen gives the corresponding range of shares.
A range can decide whether the limit held, while leaving its exact
delivery and late demands open.

`netlab inspect RECORD` prints the summary of a saved run again. It needs only the
record. For the [shared-duct
example](../README.md#run-and-build-models-from-the-command-line), `netlab inspect
records/shared.run.json --question /duct-cut --case 1` shows what failed in the duct cut
and what was delivered. For a time question, `--question /timed --timeline 0 0` opens
the first run of the first time study.

The numbers are positions that start at 0. The position of a case among all cases of the
question can differ from its number in its own failure study.

With `--json`, `data` has the full readings and `data.summary` the numbers behind the
printed lines. `--case` adds `case`, the result of Python's `case_view(outcome, offset)`
without its limits for a preview, and `--timeline` adds `timeline`, the result of
`timeline_view`. A run that exceeds the size of one `timeline_view` is refused. The case
has its complete `topology` with the effects of the failure. Frames, groups,
`navigation` and the state of wires are only in the [Python
views](python.md#explore-a-checked-run).

### Link loads in a record

For a computed placement, `run` and `build` keep the loads of the successful
control in each study. They also compare that control and all successful cases
with positive weight by the amount of traffic lost after excusing traffic. If
the largest loss is positive, the record keeps the loads of every case that
ties at that loss. A recorded zero is a measurement. To keep all loads for a
computed placement, run it with `StaticSelection(loads=True)` in Python.

Run `netlab inspect RECORD --json --question SELECTOR --case OFFSET` and read
`data.case.loads.status`. It is `observed` for recorded loads, `not_requested`
for a successful placement case with no saved loads, `refused` for a failed
placement case, and `inapplicable` for questions without this reading. If the
record has several forwarding scopes,
`inspect` lists them without the rows. To solve a case whose loads are missing,
use a Case screen request with `"loads": true` or `saved.loads_of(case)` in
Python. Either can calculate the loads without changing the saved record.
For a time run, `inspect` reports how many link load series were saved, and
[Python](python.md#time-runs-and-comparisons) reads the series of one direction.

### Compare the records of a study

`netlab compare` checks the records of a study against its plan and prints the
comparison. Give it the plan, the record of every planned row, an `--input` for each
original file and, as `--plan-sha256`, the digest that you kept. [Compare after
restart](study_plan.md#compare-after-restart) has an example.

The table has the median of each metric by variant, over the [points that the variants
share](#the-comparison-table-of-a-study). An unbounded cost or power per unit of
reliable delivery counts as the greatest value. Below the medians there is a line for
each claim, with its interval if it is established. A claim uses its own pairs, and one
with a gap shows their number, such as `3 of 4 pairs: not established`. If the report
names a `max_scale` or a `placement`, a second table shows [what the extra capacity of
each variant buys](studies.md#what-extra-capacity-buys).

With `--json`, `data` is the result of Python's `comparison_view`: the rows, the pairs
with `delta` and `usable` for each metric, and the claims. Its `summary` has the printed
numbers.

## Export the study, tables and cases

The [workspace](../ui/README.md) shows results on its Study, Tables and Case screens.
`netlab screens study|variants|table|case RUN... --request FILE` prints the same data, so that
you can use it in a script, a notebook or a spreadsheet. The command only reads the
records.

`FILE` contains the request as a JSON object. For a study, pass all of its records and
its plan with `--plan`. The plan gives the variants, the baseline, the claims and the
rows that have no record yet. The format of requests and answers follows the screens and
can change between versions.

Use `variants` for the Study overview and `--other-runs` with the optional
`--other-plan` to add a reference. An empty request chooses the reference question
by definition across corresponding rows of the selected slice, then by a unique match
of name and type, then by a unique match of type. With different coordinates, matching
definitions must be invariant within each slice. To choose the question explicitly, set
`other_scope` to an object with `question` and
`study`. From the directory of the [two runs above](#compare-two-runs-after-an-edit),
open the second run with the first as its reference.

```bash
printf '{}\n' > request.json
netlab screens variants results/capacity-2/*.run.json --plan results/capacity-2/capacity.plan.json \
  --other-runs results/capacity-1/*.run.json --other-plan results/capacity-1/capacity.plan.json \
  --request request.json
```

The two estimates describe their own networks, failures and samples. Compatible
metrics can report a difference without a paired interval. A difference of losses
requires the same offered traffic. Amounts and durations require matching units and
horizons, and limits, bandwidth levels and probability bases must be compatible.
The output uses the same [comparison fields as the SDK](python.md#set-a-second-study-beside-the-first).

The first example runs a [study of three capacities](examples/study/capacity.yaml) and
prints the share that each one delivers and its ratio to the baseline.

```bash
out=build/cli/capacity
netlab run docs/examples/study/capacity.yaml --output-dir $out > /dev/null
echo '{"selection": {"question": "placed"}}' > $out/request.json
netlab screens study $out/*.run.json --plan $out/capacity.plan.json \
  --request $out/request.json > $out/study.json
python - $out/study.json <<'PY'
import json, sys

answer = json.load(open(sys.argv[1]))
for variant in answer["variants"]:
    area = variant["values"]["area"]
    ratio = area.get("ratio", {}).get("approx", "baseline")
    print(variant["label"], area["value"]["exact"], ratio)
PY
```

```text
8 2/3 baseline
10 5/6 1.25
16 1/1 1.5
```

A table request with `"format": "csv"` prints every matching row as CSV. In this example
one of the two paths of the [diamond](../tests/data/models/placement_diamond.yaml) fails
while the routers keep their old tables.

```bash
out=build/cli/diamond
netlab run tests/data/models/placement_diamond.yaml --output-dir $out > /dev/null
cat > $out/request.json <<'JSON'
{"selection": {"question": "stale"}, "table": "cases", "format": "csv"}
JSON
netlab screens table $out/*.run.json --request $out/request.json
```

```text
variant,seed,kind,case,affected,weight,delivery,p99,p99 complete,p99 reason,loss (Gb/s),scale,lost (Gb/s),path (Gb/s),excused (Gb/s)
placement_diamond,,No failure,0,[],0,1,,false,The record does not contain reference path costs.,0,,0,0,0
placement_diamond,,cut-bd,1,"[""bd""]",1,0.5,,false,The record does not contain reference path costs.,5,,5,5,0
```

The `p99 complete` column is `false` when path stretch p99 is missing or incomplete.
The `p99 reason` column explains why. A reading that does not apply, such as `scale`
for this question, stays empty.

The tables `case_summary` and `demand_summary` have one row for a failure or a demand of a
variant, over all its runs. The largest loss is that of one run, which the last column
names by the coordinates in which the runs differ: `loss_share point` or `most point`, with
a text such as `load high · seed 2`. It is empty if the variant has one run. In
`equipment_summary` each row is of one run, and the columns that begin with `coordinate:`
have its coordinates. If a study has both the number `1` and the text `"1"` for a
coordinate, these columns say which one it is: `1 (number)` or `1 (text)`.

Names are written to CSV unchanged. A spreadsheet can take a name that starts with `=`
for a formula, so import such columns as text.

A case request names its case by `ref`, which you find as `case_ref` in a row of the
JSON table. This example opens the case with the greatest loss.

```bash
out=build/cli/worst
netlab run tests/data/models/placement_diamond.yaml --output-dir $out > /dev/null
cat > $out/table-request.json <<'JSON'
{"selection": {"question": "stale"}, "table": "cases",
 "sort": [{"key": "loss", "order": "desc"}], "limit": 1}
JSON
netlab screens table $out/*.run.json --request $out/table-request.json > $out/table.json
python - $out/table.json > $out/case-request.json <<'PY'
import json, sys

row = json.load(open(sys.argv[1]))["rows"][0]
print(json.dumps({"ref": row["case_ref"]}))
PY
netlab screens case $out/*.run.json --request $out/case-request.json > $out/case.json
python - $out/case.json <<'PY'
import json, sys

case = json.load(open(sys.argv[1]))
print(case["label"], "-", case["statement"]["text"])
for loss in case["losses"]["rows"]:
    print(loss["demand"], loss["lost"]["exact"], loss["lost"]["unit"], loss["reason"])
PY
```

```text
Case 1 - 5 of 10 Gb/s lost (50%)
d 5/1 Gb/s no path
```

The easiest way to find a field is to save an answer and read it. Answers of `study` and
`table` also list what the next request can ask for. A request with a missing field, an
unknown one or one of the wrong type is refused with exit code 2 and a message that
names the field.

| Screen | Request | Where to look in the answer |
| --- | --- | --- |
| `study` | `selection` (required), `axis`, `metric`, `limits` | `choices` lists the questions, `axes` the coordinates that vary and `metrics` the names of the metrics. `variants[].values` has the numbers, `claims` the verdicts and `cost` the equipment cost. |
| `variants` | An empty object for the default overview, or fields such as `axis`, `question`, `coordinates` and `other_scope` | `variants` lists the selected variants, `metrics` gives the plan's measurements and `other` holds the reference readings and comparisons, if requested. |
| `table` | `selection` (required), `table`, `filters`, `sort`, `group_by`, `pivot`, `value`, `limit`, `cursor`, `format` | `tables` lists the tables and `available_columns` the columns for filters and grouping. `rows` has one page of up to `limit` rows, and `next` is the `cursor` of the next page. |
| `case` | `ref` (required), `demand`, `map`, `loads` | `statement` says what was lost and `losses` by which demands. `cases` lists the other cases, `timeline` the intervals of a time run, and `map` and `loads` the drawing and the [link loads](#link-loads-in-a-record). |

A `selection` can have `question`, `study`, `state`, `variants`, `variant_keys`, `seeds`
and `records`, the content digests of runs that a row gives as `record_revision` in its
`case_ref`. A variant key is the `variant_key` of an answer, a text that keeps the types:
`20`, `20.0` and `"20"` are three variants. If the selection is `{}`, a table covers all
questions, and a study opens the first one. Each entry of `variants[].values` has a
`table_query`, a complete table request for the rows behind the number. A number has
`exact`, `approx` and `unit`. A table cell without a reading has a `reason` and a
`message` instead.

An answer also has a `snapshot` of its records. If you put it in the next request, the
command refuses records that have changed since then, with exit code 2.

With `--json` the answer is in `data` of the [reply](#published-records-and-exit-codes),
and CSV text in `data.csv`, beside `data.runs` with the numbers of runs `used` and
`planned`. A CSV table has no place to say that runs are missing. Without `--json` the
command warns of it on stderr.

The first request reads and checks each record in full and stores a summary of it in the
[user's cache](../ui/README.md#limits). Later requests take
the summary if neither the file nor the code of NetLab has changed. Records without a
summary are read side by side. `screens`, `compare` and `diff` choose the number from the
largest file, the free memory and the processors, and `--jobs N` sets it. A case, and
link loads that are not in the record, always need the full record.

## Open the local workspace

`netlab ui [PROJECT]` opens a project folder or a single file. Without a path,
it opens the Shared duct example. Use `--no-browser` to print the local URL
without opening it. Stop the workspace with Ctrl-C.

Set `--solve-seconds` (1–3600) or `--build-seconds` (1–600) to change a time
limit. The defaults are 60 seconds per solve or build and 600 seconds for a
Census map. `--rows-at-once` (1–6) and `--row-memory-mib` replace the
automatic concurrency and memory budgets. See [workspace limits](../ui/README.md#limits).

## Published records and exit codes

`run` and `build` write one file `NAME.run.json` for each row. `NAME` is the name of the
input without its extension. If a study varies coordinates, each row adds a hyphen and
its number, starting at 1.
Rows from `--seeds` add `__seed` followed by the seed. A row is saved in one step
when it finishes, including on refusal or timeout. A completed row can still have
questions without an answer.

On Linux, visible container CPU quotas can lower the processor budget. A fractional
quota counts in whole processors, with a minimum of one.
Without `--jobs`, the command uses free memory and processors to set the number of
workers. With several rows it prints the limit before they start, for example
`rows: 4 at a time, then up to 20 as memory allows (27 processors and 98 GiB to share)`.
It leaves one processor and half of the free memory to other programs when running
several processes. At most four rows start before their memory needs are known.
Each solved row makes room for one more if the workers' estimated total still
fits in the budget, using the largest process seen so far for the estimate.
If free memory falls below 2 GiB while several workers are active, the command
can stop the most recently started row and its helpers. It reports the stop on
stderr and retries the row later with fewer workers. When the automatic
scheduler has no reading of free memory, active work continues and new work
starts only when a worker can run alone.

`--jobs N` makes up to `N` worker processes available without checking free memory.
Ready rows get first use of the processes. With spare processes, `netlab run` can
divide the runs of one independent timed question across them. NetLab estimates
whether the remaining runs will finish sooner after allowing for the cost of
starting helpers. Short questions and rows under `--jobs 1` stay in one process.
The completed answer, its run order and the order of the command's output
are the same at every process count.
The [workspace's explicit row memory limit](../ui/README.md#limits) also keeps
each row's runs in one process, so the limit applies to the whole row. With the
automatic budget, each process is capped at one row budget and all processes
share the run's total memory limit. See [how Python shares solver
threads](python.md#run-model-jobs-in-python).

`--deadline SECONDS` gives each row a separate limit for its build and its solve.
The solve limit covers all of its runs and the transfer and assembly of their
answer. See [job events and limits](python.md#follow-and-cancel-a-batch).
While the rows run, stderr shows each step with the number of the row, its
coordinates, the stage and the time:

```console
[1/2] drawn_time__seed3 seed=3 · solve
[1/2] drawn_time__seed3 seed=3 · solve completed · 0.5 s
[1/2] drawn_time__seed3 seed=3 · record completed · 0.1 s
```

These two rows come from [one model run with several
seeds](time_runs.md#repeat-a-drawn-time-question-with-several-seeds).

| Exit code | Meaning |
|---|---|
| 0 | Success. This includes a violated bound, the inspection of a refused run and a valid comparison whose claim is not established. |
| 1 | A failure of the execution or the publication, or a `run` or `build` with an unsuccessful row, a question without an answer or a time run that does not cover its window. |
| 2 | An error in the usage, the input or a saved file, such as duplicate names, an output that is also an input, or a plan with another digest. |
| 130 | Interrupted. Records that were already saved stay, with the plan of the study. |

With `--json`, stdout has one object with `schema: "netlab-cli/1"`, `command`, `ok`,
`data` and `issues`. `ok` is true only if the exit code is 0. If the command as a whole
is refused, `data` is null. After an interruption or an error in the publication, `run`
and `build` list only the rows that they have saved, with the status and the path. Each
issue gives the row, the seed, the question and the place in the source where they are
known, and stderr shows the same. Exact quantities have `exact` as the text of a
fraction, `approx` as a number or null, and `unit`.
