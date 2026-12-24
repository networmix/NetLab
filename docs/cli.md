# Check, run and inspect models from the command line

Run these examples from the NetLab source tree with the [development
environment](development.md) active. The inputs come from the
[model fixtures](../tests/data/README.md).

## Check a source before running

Use `netlab check FILE` to validate a model and list its questions. Use
`netlab --json check FILE` to include the topology in the unbounded form
of Python `topology_view(topology(model))`. Bounded frames, groups and
attribute fields come from
[`preview_topology_view`](python.md#inspect-a-prepared-topology).
The reader expands each row of a [study file](study_file.md). Checking a recipe can run
its build steps. Checking writes no run record and performs no solve.
Model warnings go to stderr. In JSON each row lists them in `warnings`.
For example, use `netlab check tests/data/models/placement_diamond.yaml`.
Use `--deadline SECONDS` to bound the recipe build stage.

## Run authored models

`netlab run MODEL_OR_DIR --output-dir OUT` answers questions in an authored
NetLab-Model file or in a directory of models. A directory contributes its
immediate `.yaml`, `.yml` and `.json` files, excluding `*.run.json` records and
`*.plan.json` plans. Keep auxiliary files in another directory or use another
extension.

By default, `run` and `build` reserve a new directory under `results/` in the
current directory. Its name uses the input directory name or file stem and
the next number above the largest existing suffix, starting at 1.
Both commands print the path to stderr at the start and end. Use
`--output-dir OUT` to publish directly in OUT. An occupied record or plan
name stops the batch before solving. A competing writer cannot replace a
record during publication. Each study with report metrics publishes its
plan last. An interruption leaves complete records available and removes
an empty automatically allocated directory.

Allow space for each run. Twenty 50 MB records take about 1 GB. Delete an
unneeded run directory when done, or only your own records and plans in
a shared directory. Open a results folder in the UI or pass its record
and plan paths to `netlab screens`.

Repeat `--question SELECTOR` to select the same
questions from each model. Each selector must identify one model question,
such as `/healthy` or `'**/grow'` when there is one matching nested
question. NetLab runs the selected questions and their prerequisites in
model order. Omit the selection to run every leaf question. See
[question selection](python.md#select-questions).

Run a valid model alongside one with a negative link capacity.

```bash
mkdir -p build/cli/models
cp tests/data/models/placement_diamond.yaml build/cli/models/good.yaml
sed 's/ab: {ends: \[A, B\], capacity: 11}/ab: {ends: [A, B], capacity: -1}/' \
  build/cli/models/good.yaml > build/cli/models/bad.yaml
netlab run build/cli/models --question /healthy --jobs 2 --output-dir build/cli/records
```

`good.run.json` records delivery of all 10 Gb/s. `bad.run.json` records a
refusal at the negative link capacity. The command reports the bad row and
exits with code 1. Both files are under `build/cli/records`.

## Raise the row limit

NetLab-Model refuses to build a table above its default
[row limit](https://github.com/networmix/NetLab-Model/blob/v0.4.1/docs/limits.md#rows-per-build).
This stops a mistyped `count` before it fills
the memory. For a model that is meant to be larger, pass `--max-rows N` to
`run`, `build` or `check`. The refusal names this flag.

The limit applies to every model and external table the command builds. It
does not change an answer. The run record keeps it, so `inspect` and
`read_run` need no flag. In a recipe, it covers the starting model and the
final model. TopoGen steps build their own models under the default limit,
and a refusal inside a step does not name the flag.

## Read verdicts

The command prints a summary of each model: its name, one line for each
question and the record path. Progress and errors go to stderr, so
`netlab run ... > answer.txt` saves only the answer.

```bash
netlab run tests/data/models/failover.yaml --question under_cut \
  --question sampled_links --question margin_m3 --output-dir build/cli/records
```

```text
failover
  margin_m3      scale 1.1 (worst: case 0, no failure) · bottleneck: M1, out, 1 corridor
                 66 Gb/s of capacity, 66.6016 needed at 1.11
  sampled_links  violated in 11 of 16 draws · healthy 100 Gb/s · worst 10 (lost 90%), case 4 · BW@90 0.400 · BAC 0.700
                 traffic lost in 68.8% of draws, 30.0% of the offered volume · 90% of draws with positive demand deliver at least 40.0% of their demand
                 max_loss 0 Gb/s broken in 68.8% of draws
  under_cut      violated in 1 of 2 cases · healthy 100 Gb/s · worst 70 (lost 30%), case 1 · BW@90 0.700 · BAC 0.700
  build/cli/records/failover.run.json
```

A placement line gives these parts. A part that the answer does not hold is
left out or replaced by the reason.

| Part | Meaning |
| --- | --- |
| `violated in 1 of 2 cases` | NetLab-Model's verdict, for a question with a bound. |
| `healthy 100 Gb/s` | The delivery with nothing failed, or `healthy 90 of 100 Gb/s` when it falls short of the offer. A replay of a table from a network with failures has only `worst`. |
| `worst 70 (lost 30%), case 1` | The case with the greatest total loss among those with a positive weight. The first wins a tie. Open it with `netlab inspect RECORD --question NAME --case 1`. |
| `no case loses traffic` | Every case with a positive weight delivers its whole offer. Traffic from or to a failed site is excused from the offer, and still lowers `BAC`. |
| `BW@90 0.700` | The share of the healthy delivery available with probability 90%. |
| `BAC 0.700` | The [average share](../metrics.md#bandwidth-at-an-availability-level) over all cases. |
| `traffic lost in 68.8% of draws` | For a study with draws: how often and how much they lose. See [what the lines say](uncertain_demand.md#what-the-lines-say). |

In Python, `summary_view` gives the same numbers and `summary_text` the same
lines. See [the summary of a run](python.md#read-the-summary-of-a-run).

With [NetLab-Sim installed](time_runs.md), a `loss_over_time` question
gives the lost volume in the model's units and the start of the final
stable interval.

```bash
netlab run tests/data/models/timed_loads.yaml --question timed \
  --output-dir build/cli/records
```

```text
timed_loads
  timed  lost 250 Mb, stable from 50 ms
         lost for 50 ms
  build/cli/records/timed_loads.run.json
```

[Read the loss line](time_runs.md#read-the-loss-line) explains its other forms.
Add `--loads` to [see where traffic was lost](time_runs.md#see-where-traffic-was-lost).

The verdict counts
draws for a drawn study and judged cases for an exact study with more
than one judged case. The healthy reference of a drawn study is judged
even when no draw lands on it. When it breaks a bound, or the study has no
draws, the line reports the healthy verdict and the draw counts separately, as in
`violated in the healthy reference (all 4 draws held)` or
`held in the healthy reference (0 draws)`. A question with several studies
gets one line for each failure set and maintenance state. A maximum-scale
line gives the answer and, when more than one case is judged, the case
with the least scale. A case in which every multiple fits, such as a failure
that excuses every demand, sets no limit. With several studies it adds the
least scale of each, or `every multiple fits` for a study with no limited case.
A search that reaches its `up_to` or offer-range limit with a fit
prints `scale at least` with its lower bound and stop reason.
The `two_sets` question of `tests/data/models/backup_path.yaml` prints these lines.

```text
  two_sets  scale 1.12 (worst: case 1 under mb-down, link mb down)
            healthy scale 1.25 · bottleneck not established: no boundary between places rules out the next step
            nearest: M, out: 190 Gb/s of capacity allow 2.37
            at 1.25: 100 must cross, 100 cross
            under mb-down: scale 1.12
            under mc-down: scale 1.25
```

### What holds the maximum scale

A `max_scale` line also names the `bottleneck` of the network with nothing
failed or drained: a group of places whose links cannot carry what has to cross
them at the next step of the search. Places are those of the map: a city, or a
site that stands in none. A corridor is all links between two places.

| Part | Meaning |
| --- | --- |
| `bottleneck: M1, out, 1 corridor` | The place `M1` and the direction. Two places are both named, as in `A and D`, and a larger group by its place with the most capacity across the boundary, as in `Denver Aurora and 8 more places`. The smaller side of the boundary is named: out of it is into the rest. |
| `66 Gb/s of capacity, 66.6016 needed at 1.11` | Traffic whose sources are all inside and whose destinations are all outside, or the reverse for `in`, needs more than the links carry. Both numbers are whole units of the answer's `quantum`, rounded as in a placement. With this quantum no routing delivers all of it, so a change of routing cannot help. |
| `bottleneck not established` | The search found no proof and could not rule one out within its work or numerical limits. |
| `no boundary between places rules out the next step` | No group of places has to send or receive more than its links to the others carry, so the limit has another cause. The search does not name it. It can be the rules of the paths, the way traffic is placed, several corridors together or links inside a place. |
| `nearest: M, out: 190 Gb/s of capacity allow 2.37` | The boundary found that is closest to its limit, and the last step of the search that it allows. Among the boundaries found that first fall short at the same step, NetLab chooses the one with the smallest capacity as a share of the traffic that must cross it at that step. Something else stops the network before it, such as the split over equal paths. |
| `at 1.25: 100 must cross, 100 cross` | What has to cross the nearest boundary at the scale that fits, and the recorded load over it. Traffic that only passes through can make the second number larger. |

A search that ends at `up_to` or fits every multiple names no bottleneck.

A placement question with `max_delay` extends its verdict. For a study
with more than one judged case and positive offered traffic in at least one
judged delay group, the verdict line names the first case and group with the
smallest share of offered traffic within its time limit. The `ny-chi-10ms` question of
`tests/data/models/delay_bound.yaml` starts with this verdict.

```text
  ny-chi-10ms  violated in 3 of 8 cases (worst: case 3, physical NYC-ATL down, physical NYC-CLE down, physical NYC-PIT down; 0 of 80 Gb/s for ny-chi within 10 ms)
```

If every multiple fits in every judged case and the question has no `up_to`,
the command reports a refusal and exits with code 1. A violated bound is an
answer and does not change the exit code. See
[verdicts in a model study](../metrics.md#verdicts-in-a-model-study).

## Build and run generated models

The same file works with `netlab run`, `netlab build` and `netlab check`.
Both run and build execute an optional recipe and answer questions.
Use `build --save-model FILE` for a single row. The starting declarations
are at the root, alongside `recipe` and `study`. Each step's input paths are
relative to the source file. Use `add` for declarations that refer to
generated objects. The final model and step digests go into the run record.

Use `netlab run docs/examples/study/capacity.yaml` to run a sweep and save
`capacity.plan.json` beside its records in `results/capacity-1` on the first run. A file with report metrics selects
questions from the completed models. Its plan records the selected names,
the source digest, coordinates and settings. The command prints the plan's
SHA-256 for reopening it. A baseline requests a comparison. Declare
`shared_through` for a generated pair. Name the last common step or use
`shared_through: start` to share only the starting model. NetLab checks
the boundary as each pair becomes available. A mismatch stops the run and
keeps already published records. The [study summary](study_file.md) names
rows with identical models in each `Same model` line.
The comparison is descriptive unless the file declares claims.

With a baseline, `run` shows the same table as `compare` even if a row or
question was refused. It still reports the refusal and exits with code 1.
The table requires a published record and matching plan receipt for every
row. An interrupted study or one where no row completed has no table.
If the comparison itself fails, `run` still gives the plan path and all
readable answers and refusals. It reports the comparison error against
the source file and identifies any record it cannot reopen. A comparison
error alone gives exit code 2. A refusal keeps exit code 1. In a directory,
the other studies still run.

If any metric has gaps, each metric shows how many planned pairs have a
usable difference across all variants and how many points the medians
share. Suppose the baseline has readings at seeds 1 and 2 and the variant
at 2 and 3. Both medians use just seed 2. A variant with no reading for
the metric shows `none` and leaves the other variants' points intact.
If the variants with readings have no point in common, no median is shown.
Healthy load ranges cover each variant's available rows, with counts
such as `(2 of 3)` when some are missing. The table does not rank variants.

With `--json`, a refusal leaves `ok` false and the reason in `issues`.
For a single study, each entry in `data.summary.metrics` gives `pairs`
(`usable` and `planned`) and `common_points` for the medians. Each
variant's `count` is the number of rows with a value before matching.
See `data.comparison.pairs` for the individual differences and reasons.
For a directory, each study has its own fields in `data.studies`.

This recipe starts from the supplied placement model in `tests/data/models`.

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

`build/cli/records/metro.run.json` contains the checked effective model and
the geography step and its input digest. It adds metro A and still delivers
10 Gb/s for `healthy`. Open the file in Python to read that delivery.

```python
from pathlib import Path

from netlab import read_run

metro = read_run(Path("build/cli/records/metro.run.json"))
(healthy,) = metro["healthy"].cases
delivery = healthy.delivered["d"]
print(f"{delivery.amount} {delivery.unit}")  # 10 Gb/s
```

Add `--save-model FILE` to keep the built model as a `.json` or `.yaml`
file that `netlab run` and NetLab-Model's `read_model` open. It takes a
single recipe. The file holds the checked effective model of the record. The
command never replaces a file. If FILE exists, it exits with code 2 before the
build. If FILE appears during the build, it keeps that file and exits with
code 1. It writes nothing if the build fails.

The available steps are `geography`, `geography_from_census`, `sites`,
`site_links`, `traffic`, `sizing`, `augment`, `ports`, `wiring` and `equipment`.
For trusted custom Python steps, see [Compose recipe steps](python.md#compose-recipe-steps).
Reading a saved geography works with the base installation. Add
`'netlab-topogen[geography]'` to the [install command](../README.md#install)
for Census generation, gravity traffic or hose traffic.

For `check`, the named source is the primary grant. Repeat
`--input PATH` for every dependency. Local `build` assumes trusted
recipes unless you add `--input` to limit their reads. The recipe above
needs both
`--input tests/data/models/placement_diamond.yaml` and
`--input build/cli/recipes/metro.yaml` from the checkout root.

## Compare two runs after an edit

Start in a fresh directory with a copy of
[`capacity.yaml`](examples/study/capacity.yaml). Run `netlab run capacity.yaml`,
change `demands.d.rate` from 12 to 16, then run the same command again.
The second invocation suggests the first command below.

```sh
netlab diff results/capacity-1 results/capacity-2
netlab diff results/capacity-1 results/capacity-2 --jobs 2 --json
```

With 8 and 10 Gb/s of capacity the extra 4 Gb/s goes to capacity loss.
With 16 Gb/s all four extra Gb/s arrive. Each pair shows after minus before.
The loss shares use different offers, so the report gives both shares and
explains why it omits their difference. BAC and BW@X depend on delivery
without failures. Shares also require the same traffic per demand and flow.
Equal totals can hide a change of destination or a shift between demands.
A maximum scale requires the same demand matrix and resolved search grid.

Give it two run records to compare them with each other, for example two rows of
one study:

```sh
netlab diff results/capacity-1/capacity-1.run.json results/capacity-1/capacity-3.run.json
```

`diff` reads the saved records and plans without opening the original inputs
or solving again. Give it two directories that contain the files directly.
It checks each plan's membership and receipts. Missing or substituted records,
duplicate coordinates, links to records and conflicting revisions within a
source stop the comparison. A study with declared metrics but no plan is
marked unfinished. Only available rows are compared. A valid report can
contain refusals or no pairs. For claims within a study use [`compare`](study_plan.md).

One source on each side pairs directly. Multiple sources pair by filename.
Rows pair on all coordinate names and values, including any seed axis.
Questions pair by address, type, study and state. Common edits appear once.
For a generated model the plan can supply both the initial model and the
recipe steps. The report identifies missing source information. An external
file change appears by name and digest. A changed package or an unknown
build limits attribution.

The first lines show equipment changes, price, scale, a changed healthy offer,
mean and worst loss, verdict changes and the largest changes in loss by
demand. A priority change can shift all the loss to a different demand while
total delivery stays the same. For failure studies, demand losses are weighted
means over cases. Without failures they describe the healthy network, or the mean
of the draws if the demand is drawn. Such draws are matched by their number: a draw
is subtracted from the one with the same demand and failures, and the means only
if all draws of both runs match.

On equipment present in both runs, a change to the selection in `failures` or
`random_failures`, or to the targets, effects or intervals in `outages`,
prevents subtraction. If a scheduled outage cuts an entire trunk, adding a
line to that trunk still allows comparison. A change to what fails together
with a failed element also prevents subtraction: through domains, chains of
segments, or a conduit whose carriers have all failed. Only equipment present
in both runs counts, so a new line in a domain of all lines still allows
comparison. A new carrier in a conduit allows it if the failure study fails
one element at a time and nothing else fails in the run. Otherwise the
carriers beside it could fail together and take down the conduit in only one
of the runs. Changes to the sets that a policy names, or an element that moves
from one set to another, are changes to its law.

Failures that follow a value of a campaign are compared by what they do: which
elements each value breaks, which of them one draw decides together, with which
odds and effect, when, and for how long. The names of failure sets and their order
do not matter, and another plan, stage, patience or rollback still allows
comparison. If the campaigns of the two runs reach other elements or set other
values, both models are asked what would fail at all of these. The runs are
subtracted if that is the same, with the same equipment in the failure domains of
these elements. They are not if a set picks some of its elements (`any`) among
others in each run, or if a model refuses that question. Sets with `any` and modes
must also be written alike, since other ways to write the same odds are not
recognized. The reason is given each time. A different `quiet_time`, `finish_by` or `controller_phase`
prevents subtraction too.

Check the warnings for
changes in the failure population, weights, `time_to_failure` or
`time_to_repair`. The random process settings matter even when no failure
occurred. Each answer lists up to three cases, ranked by absolute change in
loss or flow and then in weight. Use `--json` for all cases. Sample weights
are fractions of the draws in each run. A change in the observed frequencies
alone cannot establish that the failure law changed.

Read the law, seed and draw count alongside the answers. Under
`weight_by: capacity`, expanding a link can increase how often it fails in
the sample. Even an identical seed can select different objects. Check equal
demand and failure conditions with independent repeats before attributing a
change to resilience. The report keeps each run's own statistics separate.

## Inspect and compare saved results

Use `netlab inspect records/shared.run.json` for the
[shared-duct example](../README.md#run-and-build-models-from-the-command-line).
It prints the same summary as `netlab run`.
Add `--question /duct-cut --case 1` for the cut's delivery and failures.
For a time question, use `--question /timed --timeline 0 0` to open the
first time study and run. The indices are zero-based positions in the
checked collections for the selected question. A case's number inside
its study can differ from its position in the outcome.

With `--json`, `data` also holds the full readings, and its `summary` holds
the numbers behind the printed lines. With `--case`, `case` holds the readings of Python
`case_view(outcome, offset)`, without preview limits. Its `topology` is
the unbounded form with the case effects, without a frame, `navigation`,
groups or wire states. For those, use the
[Python views](python.md#explore-a-checked-run). `run` and `build` request
no directional loads, so a placement case reads `not_requested`. Other
question kinds read `inapplicable` and a failed case `refused`. `inspect`
selects no scope, so a record with loads in several scopes lists the
scopes without rows. With `--timeline`, `timeline` holds `timeline_view`, which refuses a run
whose evidence exceeds one view. For a run with link loads it prints their
counts, and Python reads the series of one direction. See
[time runs and comparisons](python.md#time-runs-and-comparisons).

Use [`netlab compare`](study_plan.md#compare-after-restart) with the
original input grants, every planned record and the independently saved
`--plan-sha256`. Standalone `inspect` needs just one published run.
`compare` prints the median of each metric by variant and a line for each
declared claim, with its interval when one is established. Medians use
the same common points as in `run`. An unbounded cost or power per unit
of reliable delivery counts as the greatest value. Each claim uses its
own pairs and normalization. If the report names a `max_scale` or `placement`, a
table below says [what the extra capacity of each variant
buys](studies.md#what-extra-capacity-buys). Without prices in the model it gives
the gains alone.
A claim with a gap shows its usable count,
for example `3 of 4 pairs: not established`.
With `--json`, `data` is Python `comparison_view`: the rows, each pair's
readings by metric with `delta` and `usable`, and the claims. Its `summary`
holds the printed numbers.

## Export the study, tables and cases

`netlab screens study|table|case RUN... --request FILE` prints the data that the
[workspace](../ui/README.md) shows on its Study, Tables and Case screens. Use it
to put these numbers into a script, a notebook or a spreadsheet without opening
a browser. It reads published records and does not change them.

The first question about a record reads and checks it in full, then stores a
summary in the [user's cache](../ui/README.md#open-your-files-and-resume-a-study).
Later questions hash the file and take the summary, as the workspace does. A
record is read again if it or the code of NetLab has changed, or if its summary
is missing or damaged. A case, and link loads that the record does not hold,
always read their record in full.

`--jobs N` reads up to `N` records at once when they have no summary yet. The
default is 1. Each reading process needs memory for one opened record.

`FILE` holds the request as a JSON object. Pass every record of a study and its
plan with `--plan`: the plan gives the variants, the baseline, the claims and
the rows that have no record yet. The format of requests and answers follows the
screens and can change between versions.

The first example runs a [sweep of three capacities](examples/study/capacity.yaml)
and prints the delivered share of each and its ratio to the baseline.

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

A table request with `"format": "csv"` prints every matching row as CSV. Here
one of the two paths of the [diamond](../tests/data/models/placement_diamond.yaml)
fails while the routers keep their old tables.

```bash
out=build/cli/diamond
netlab run tests/data/models/placement_diamond.yaml --output-dir $out > /dev/null
cat > $out/request.json <<'JSON'
{"selection": {"question": "stale"}, "table": "cases", "format": "csv"}
JSON
netlab screens table $out/*.run.json --request $out/request.json
```

```text
variant,seed,kind,case,affected,weight,delivery,p99,loss (Gb/s),scale,lost (Gb/s),path (Gb/s)
placement_diamond,,No failure,0,[],0,1,,0,,0,0
placement_diamond,,cut-bd,1,"[""bd""]",1,0.5,,5,,5,5
```

CSV writes names as they are. A spreadsheet can read a name that starts with `=`
as a formula, so import such columns as text.

A case request names its case by `ref`. Take it from `case_ref` in a row of the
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

To find a field, save an answer and read it. Study and table answers also list
what the next request can ask for. A request with a missing, unknown or wrongly
typed field is refused with exit code 2 and a message that names the field.

| Screen | Request | Where to look in the answer |
| --- | --- | --- |
| `study` | `selection` (required), `axis`, `metric`, `limits` | `choices` lists the questions, `axes` the varied coordinates and `metrics` the metric names. `variants[].values` holds the numbers, `claims` the verdicts and `cost` the equipment cost. |
| `table` | `selection` (required), `table`, `filters`, `sort`, `group_by`, `pivot`, `value`, `limit`, `cursor`, `format` | `tables` lists the tables and `available_columns` the column names for filters and grouping. `rows` holds one page, up to `limit` rows, and `next` is the `cursor` of the next page. |
| `case` | `ref` (required), `demand`, `map`, `loads` | `statement` says what was lost, `losses` by which demands and `cases` lists the other cases. `timeline` holds the intervals of a time run, and `map` and `loads` the drawing and the link loads. `"loads": true` solves the case again if the record has no loads. |

A `selection` takes `question`, `study`, `state`, `variants` and `seeds`. With
`{}`, a table covers every question and a study opens the first one. Each entry
of `variants[].values` has a `table_query`, a ready table request for the rows
behind the number. A number has `exact`, `approx` and `unit`. A table cell
without a reading has a `reason` and a `message` instead.

An answer also carries the `snapshot` of its records. Put it in the next request,
and the command refuses records that have changed since, with exit code 2.

With `--json`, the answer is in `data` of the [reply](#published-records-and-exit-codes)
and CSV text is in `data.csv`.

## Published records and exit codes

`run` and `build` publish one atomic `NAME.run.json` per row. The name comes
from the filename without its final extension. For a sweep, each name ends
with a hyphen and the one-based row number. `--jobs N` limits concurrent
tasks (default 1). `--deadline SECONDS` applies separately to the build
and solve stages. See [job events and limits](python.md#follow-and-cancel-a-batch).

Each row is published when it finishes, including refusals and timeouts.
A completed row can have both answered and unanswered questions.
While a batch runs, stderr shows each step of a row with the row's number,
coordinates, stage and time:

```console
[1/2] drawn_time__seed3 seed=3 · solve
[1/2] drawn_time__seed3 seed=3 · solve completed · 0.5 s
[1/2] drawn_time__seed3 seed=3 · record completed · 0.1 s
```

See
[time runs](time_runs.md#repeat-a-drawn-time-question-with-several-seeds)
for running one model with several draw seeds.

| Exit code | Meaning |
|---|---|
| 0 | Success, including an answered bound violation, inspection of a valid refusal, or a valid comparison with an unestablished claim. |
| 1 | Execution or publication failure, or a run/build with an unsuccessful row, an unanswered question or an incomplete time window. |
| 2 | Usage, validation or artifact error. Examples include duplicate names, overlapping inputs and outputs, and a mismatched plan digest. |
| 130 | Interrupted. Committed records stay available, as do previous records for unfinished rows. |

With `--json`, stdout carries one UTF-8 object with `schema: "netlab-cli/1"`,
`command`, `ok`, `data` and `issues`. Without it, stdout carries the summary. Only exit 0 sets `ok` to true.
A global validation error has null `data`. Diagnostics go to stderr with
row, seed, question and location where available. On interrupt or
publication error, run/build report only the row names, statuses and
paths confirmed published by that invocation. Exact quantities carry
`exact` as rational text, `approx` as a number or null, and `unit`.
