# NetLab

NetLab answers network questions from NetLab-Model in Python through
[NetGraph](https://github.com/networmix/NetGraph). It also reads its
`netlab-run/2` run records to report how much traffic survives failures, how
latency changes, and what the modeled equipment costs and consumes.

## Install

Use Python 3.11 or later in a virtual environment of its own. To install the command:

```bash
python -m pip install netlab
```

The command also installs NetGraph (`ngraph`), NetLab-TopoGen
(`netlab-topogen`) and the other dependencies from PyPI;
[pyproject.toml](https://github.com/networmix/NetLab/blob/main/pyproject.toml) lists their supported versions.

ipSpace's `networklab` package installs a command of the same name, so use separate environments for the two tools.

To use the included examples, clone the repository with Git and create its environment:

```bash
git clone https://github.com/networmix/NetLab
cd NetLab
make dev
source venv/bin/activate
```

Run the commands below from the repository root.

## Run and build models from the command line

`netlab run MODEL_OR_DIR --output-dir OUT` answers questions in an authored
NetLab-Model file or in a directory of models. A directory contributes its
immediate `.yaml`, `.yml` and `.json` files, except recipe files and
`*.run.json` records. Repeat `--question NAME` to select the same questions
from each model. Without a selection, each model supplies its own questions.

Try a two-model run with one wrong input:

```bash
mkdir -p build/cli/models
cp tests/data/models/placement_diamond.yaml build/cli/models/good.yaml
sed 's/ab: {ends: \[A, B\], capacity: 11}/ab: {ends: [A, B], capacity: -1}/' \
  build/cli/models/good.yaml > build/cli/models/bad.yaml
netlab run build/cli/models --question healthy --jobs 2 --output-dir build/cli/records
```

`good.run.json` records delivery of all 10 units. `bad.run.json` records a
refusal at the negative link capacity. The command reports the bad row and
exits with code 1. Both files are under `build/cli/records`.

After each record path, the command prints a line for each answered
placement question with a bound and each maximum-scale question:

```bash
netlab run tests/data/models/failover.yaml --question under_cut \
  --question sampled_links --question margin_m3 --output-dir build/cli/records
```

```text
build/cli/records/failover.run.json
margin_m3: scale 11/10 (worst: case 0, no failure)
sampled_links: violated in 11 of 16 draws
under_cut: violated in 1 of 2 cases
```

A placement line states the module's verdict and counts the judged cases, or
the draws of a drawn study. The healthy reference of a drawn study is judged
even when no draw lands on it. When it breaks a bound, or the study has no
draws, the line names it and gives the draws apart, as in
`violated in the healthy reference (all 4 draws held)` or
`held in the healthy reference (0 draws)`. A question with several studies
gets one clause for each failure set and maintenance state. A maximum-scale
line gives the answer and, when the question has more than one case, the case
with the least scale. A case in which every multiple fits, such as a failure
that excuses every demand, sets no limit. With several studies it adds the
least scale of each, or `every multiple fits` for a study with no limited case.
The `two_sets` question of `tests/data/models/backup_path.yaml` reads:

```text
two_sets: scale 28/25 (worst: case 1 under mb-down, link mb down); scale 28/25 under mb-down; scale 5/4 under mc-down
```

A placement question with `max_delay` extends its verdict line. For a study
with more than one judged case and positive offered traffic in at least one
judged delay group, the verdict line names the first case and group with the
smallest share of offered traffic within its time limit. The `ny-chi-10ms` question of
`tests/data/models/delay_bound.yaml` reads:

```text
ny-chi-10ms: violated in 3 of 8 cases (worst: case 3, physical NYC-ATL down, physical NYC-CLE down, physical NYC-PIT down; 0 of 80 Gb/s for ny-chi within 10 ms)
```

If every multiple fits in every judged case and the question has no `up_to`,
the command reports a refusal and exits with code 1. A violated bound is an
answer and does not change the exit code. See
[verdicts in a model study](metrics.md#verdicts-in-a-model-study).

`netlab build RECIPE_OR_DIR --output-dir OUT` generates models with TopoGen
and answers all their questions. Give it one `NAME.recipe.yaml` or
`NAME.recipe.yml` file, or a directory containing such files. Recipe files use
the same YAML reading rules as model files. The file's `recipe` is a nonempty
list of TopoGen steps. Start from an empty document,
or set `model` to a path or an inline starting document. Paths in the
recipe, including the starting model and step input files, are relative to
that recipe file. If a built-in or external step's result is refused, the
record lists the model places followed by the step's entry in the recipe file.

```bash
mkdir -p build/cli/recipes
cat > build/cli/recipes/metro.yaml <<'YAML'
physical: {A: {attrs.kind: metro}}
YAML
cat > build/cli/recipes/metro.recipe.yaml <<'YAML'
model: ../models/good.yaml
recipe:
  - geography: {file: metro.yaml}
YAML
netlab build build/cli/recipes --deadline 15 --output-dir build/cli/records
```

`build/cli/records/metro.run.json` contains the geography step and its input
digest, the effective model in `provenance.model.document`, and the answers.
It adds metro A and still delivers 10 units for `healthy`. The available
steps are `geography`, `geography_from_census`, `sites`, `site_links`,
`traffic`, `sizing`, `ports`, `wiring` and `equipment`. Use the Python
pipeline to supply your own steps.

Both commands publish one atomic `NAME.run.json` per row. The name comes
from the filename without `.recipe.yaml` or `.recipe.yml` for a recipe,
and without the final extension for a model. Duplicate names, an empty
input directory and overlapping inputs and outputs are usage errors
(exit 2). `--jobs N` limits concurrent tasks (default 1). The optional
`--deadline SECONDS` starts with each worker task and applies separately
to building and answering.

Each row is published when it finishes, including refusals and timeouts.
The command exits with 0 when all rows succeed or 1 when a row fails, a
question goes unanswered or a time run stops early. Ctrl-C exits with 130
and preserves published records, including any previous record for an
unfinished row. See [time runs](docs/time_runs.md) for running one model
with several draw seeds.

## Run a NetLab-Model model in Python

NetLab's base installation includes NetLab-Model and NetGraph. Given a
validated NetLab-Model model, `run_model`
answers selected questions and their prerequisites in the calling process.
It starts no child process and writes no files.

```python
from netlab_model import read_model

from netlab.simulation import run_model

model = read_model("tests/data/models/placement_diamond.yaml")
record = run_model(model, names=("stale",))
(stale,) = record.questions
print(stale.answer.studies[0].leaf_value("delivered", 1))  # [5]
```

In the example, case 1 cuts one of two equal-cost branches. The kept
forwarding still sends half of the 10-unit offer to that branch, so only 5
arrive. With no `names` selection, the module orders and runs all questions.
Pass external forwarding tables as `results=` and a NetGraph thread budget
as `workers=`. To retain optional readings, pass a NetGraph `Outputs`
selection, for example `Outputs(cost_distribution=True)` for delivered units
by path cost. A forwarding replay such as `stale` refuses that reading,
because installed forwarding does not expose the final paths.
Placement and recorded replay round available bandwidth down to whole units
of the solver quantum and round offers up. A direction with positive capacity
smaller than one quantum is refused. Choose a finer resolution for that
model. A demand's `exclude` and a `max_flow` question's `exclude` restrict
the paths the solver can use.
For a placement with a measured `max_delay` bound, read the counts with
`Study.delay_within(case)`. The command-line verdict reports whether the
bound held.
A maximum-scale question searches on the grid its model states: its
`resolution`, and `up_to` when written. A drawn study draws with the `seed`
its model writes; for another draw, run the model `model.with_seed(question,
seed)` returns. `run_model` and `ModelJob` take neither setting.

The in-memory `RunRecord` retains the model, settings, selected outputs,
elapsed time and ordered question records. Each question record has its own
elapsed time and one of three statuses. `answered` carries the attached
answer. `refused` carries the rules, messages and locations supplied by the
module or engine. `not_answered` names missing inputs, such as a prior
answer that was refused. Neither issue interrupts an independent question,
and neither counts as a numeric answer. An invalid question selection keeps
its located refusal on the run record and starts no question.

To answer `loss_over_time`, install the `sim` extra. See [Time runs](docs/time_runs.md)
for the Python and `netlab run` examples, exact time metrics, and published observations.

## Run model jobs in Python

Use `ModelJob` and `run_jobs` to run independent rows in spawned processes.
Each row has its own output path and optional wall-clock limit, measured
from the start of its worker task. A timed-out row records `timeout` and
its reason. Completed rows are published as soon as they are collected,
including while another row is still running. Retry by submitting only
the rows you want to replace.

```python
from pathlib import Path

from netlab.jobs import ModelJob, run_jobs

if __name__ == "__main__":
    job = ModelJob(
        "kept",
        Path("tests/data/models/placement_diamond.yaml"),
        Path("build/kept.run.json"),
        names=("stale",),
        workers=1,
        timeout=10,
    )
    run = run_jobs([job])["kept"]
    # The answer as NetLab-Model publishes it: the netlab-answers document.
    (answer,) = run["questions"][0]["observation"]["document"]["answers"]
    cases = answer["result"]["studies"][0]["cases"]
    print([demand["delivered_units"] for demand in cases[1]["demands"]])  # [5]
```

An input can be a model document mapping or a `Path`. To generate variants
before execution, use `netlab.pipeline.run_pipeline` with TopoGen recipes.
The [two-site study](experiments/two_site/study.py) builds two WAN variants
from one source and publishes their placement and capacity results.
A published job records the effective model and what its answers depend on.
To repeat the calculation from a published record, see
[Repeat a recorded run](dev/ARCHITECTURE.md#repeat-a-recorded-run).
Set `ModelJob.price_equipment=True` to publish exact CAPEX and power totals
from the model used by the worker.
Add `reference_cost: True` to a row's `outputs` to publish NetGraph's latency
reference for each computed placement: per placement row, the least cost of a
path the healthy network can forward, honouring transit and ignoring failures
and drains. A question that cannot publish a reading it is asked for, such as
`loads` for a scale search, whose best placement publishes `edge_flows`, is
refused at that output (rule `unpublishable-output`); the row's other
questions are answered.
Each answered question's observation is the `netlab-answers/2` document
NetLab-Model projects for it; see
[run records](dev/ARCHITECTURE.md#run-records) for provenance, the reuse key
and metrics on the published observations.
`netlab.metrics.model` reads a record's placement bandwidth, worst scale and
equipment totals; see
[verdicts in a model study](metrics.md#verdicts-in-a-model-study).

For several variants or repeats, [write a study in Python](docs/studies.md).
The report selects readings and pairs rows by their coordinates.

## Read and compare metrics

A [study](docs/studies.md) declares the questions and metric versions its
jobs must record. Use `netlab.measure` with one published record to read
delivered bandwidth, maximum scale, availability, equipment rates and latency
stretch. Use `netlab.compare` with the planned rows and their records to
measure every row and test named comparisons between matched rows.
Unavailable readings carry a reason.

For individual records, `netlab.metrics.model` provides bandwidth, equipment
and verdict readings. See the [metric reference](metrics.md) for what each
reading measures and [failure policies](docs/failure_law.md) for putting
several designs on a common failure-rate scale.

## Search model variants

A research project varies a model and keeps the variants that score best. It
is a directory with `program.md` (the goal, for the proposal backend),
`hypothesis_template.yml` (the parameters: `int`, `float` or `enum`, with ranges
and defaults), `objective.yml` and one way to build a candidate:

- `base_model.yml`: a NetLab-Model document whose top-level `vars` hold the
  parameters: each parameter names a `vars` value, which the model reads as
  `$name`, and a candidate is the model with the proposed values; or
- `config.yml` with `generator: module:function`, a function of the parameters
  that returns a `netlab.autoresearch.candidate.Candidate`: a model document, or
  a starting model with a TopoGen recipe and `steps: module:attribute`, the
  steps it uses. The module is named in full (`package.module`); an empty or
  relative module name is refused at its place.

`config.yml` also holds `seed`, the proposal seed of the `mock` backend. Every
YAML file of a project, and every proposal, is read under the model language's
reading rules: a duplicate key, a scalar that YAML 1.1 and 1.2 read differently
(`012`, `on`, `4e1`) or a `null` is refused with its file (or the response),
line and column, and so is a value of another type than its field takes (a flag
as a range bound or a default, text as a list of enum values, a list as a
`reading`, a `generator` that is not a function). The files `init` writes and
the mock's proposals quote every text, so a question or value `'4e1'` stays
text.

Every candidate runs as a model job with all of its model's questions and is
published under `results/`. The objective names what it reads from that record:

```yaml
direction: maximize
primary_metric: scale_a
metrics:
  scale_a: {reading: max_scale, question: scale_a}  # the answer's scale
  power: {reading: power}                           # priced watts
constraints:
  - {metric: power, operator: "<=", value: 40}
```

The readings are `max_scale` and `bandwidth_area` (`placement_bandwidth`'s
area) of a named question, and the priced `power` and `capex` of the model,
which turn on `price_equipment`. A `bandwidth_area` metric of a question with
several failure studies names one,
`{reading: bandwidth_area, question: q, study: cut}`; without the name the
entry is an error located at the metric. The area reads no probability level,
so the objective states none. Constraints compare exact values (`>=`, `<=`,
`==`): a limit is read from the digits written (`39.9999999999999999` stays
below 40, `040.00` is 40; a bare `017` is refused, as YAML reads it two ways)
or as a quoted fraction (`"2/3"`), and the bandwidth area is computed
from the record's exact delivery units. A candidate that fails a constraint is
`infeasible` and is never the best; the best is chosen on exact scores, and of
equal scores the earliest stays. A metric with no value, such as a
`max_scale` question where no scale fits, makes the entry a
`validation_error` with the reason. Before any candidate runs, the model built
from the default values, its recipe included, must ask each named question with
the right type, and an objective that reads one question as two types is
refused.

`netlab autoresearch init MODEL --output DIR` creates a template project that
maximizes the model's `max_scale` question (`--question` picks one of several).
Each number or single-line text in the model's `vars` becomes a parameter that
takes only its written value (an `int` or `float` with that value as both
bounds, or an `enum` of that text); widen them in `hypothesis_template.yml`.
`config.yml` gets `seed: 1`.
`netlab autoresearch run DIR` asks a backend for parameter values, runs and
scores each candidate and appends it to `experiment_log.jsonl`. Values that
already scored as feasible are not run again: the entry is `cached` with the
earlier score. Every few scored entries, and when a new best
replaces an old one, the backend updates the notes in `memory/`. `--timeout`
limits each candidate: the timeout applies to TopoGen recipe execution and to
the model job. The project's Python generator runs before these stages. The
start check builds the default candidate (its model file read, its recipe run)
in a worker within the same limit; a check that runs out refuses the start. A
candidate that exceeds the timeout is logged with the stage that ran out. The
default backend, `mock`, needs no network: its
answer depends only on the project's `seed` and the prompt, and the prompt only
on the project directory, so running 3 experiments and then 2 more proposes the
same candidates as running 5. A project without a `seed` is refused by the
mock. In Python a run takes the loaded project:
`AutoResearchRunner(RunConfig(load_project(path), SeededMockBackend())).run()`.
`load_project` makes the directory absolute, so a later change of the working
directory moves nothing. The mock holds no project: with each request the run
gives it the project the run is bound to, so the seed it proposes with is the
seed it logs. The seed is read only from `config.yml` (`Project.config`), and
the log identity includes that config, so a project carrying another config
does not continue the log. A notes update that an interruption cut short, or
whose notes could not be saved, is finished before the next proposal; if its
notes still cannot be saved, the run stops with the update due, naming the
file. `best_hypothesis.yml` is rebuilt from the log. A run refuses a directory whose
project files, settings or installed packages changed since its log began (a
package change names the package and both versions, or both commits or file
sources at one version), and, at every call, one
whose scored candidates (success, infeasible or cached) would now read other
inputs: another model document, another recipe or a changed file that a recipe
step declares. A model document is identified as the model module writes it
(`inputs` key `model document`), a recipe in step order (`recipe`) and a file
by its bytes (`file <path>`), so reordered steps or routes are other inputs,
whatever a file is called. A candidate whose worker read other
bytes than were digested when it was submitted, at any of its reads, is refused
with the path, not scored. A log line that is not one complete entry, each
field of its type and written once (map keys text, floats finite, parameter
values numbers, text or flags), stops the run with the file, line and field,
and so does a notes file in `memory/` whose note is not of that shape; nothing
is skipped or rewritten. The same check runs before each write: an entry,
log metadata or note of another shape is refused, naming the field, and the
file stays as it was. An integer is compared as an integer: a proposed
`10**309` for a parameter on 0 to 4 is out of range, never made a float.

A sweep runs every value of one parameter with the others at their defaults
(`netlab autoresearch sweep DIR --param NAME --output OUT`), or every pair of
values of two (`cross-sweep DIR --params A B --output OUT`). Its parameters need
enum values or an int range, whose bounds and step are written as integers
(`1.0` and `1.0000000000000001` are refused); the grid is counted in exact
integers.
`--processes` runs points at once; calling the sweep again runs only points
that did not score, such as a timeout, after the same input check as `run`.

```python
from pathlib import Path

import yaml

from netlab.autoresearch.project import init_project
from netlab.autoresearch.sweep import run_sweep

if __name__ == "__main__":
    project = init_project(
        Path("tests/data/models/mini_dcbb.yaml"), Path("build/dcbb")
    )
    values = {"type": "enum", "values": [0, 50, 100], "default": 50}
    (project / "hypothesis_template.yml").write_text(
        yaml.safe_dump({"params": {"path_b": values}})
    )
    (project / "config.yml").write_text("seed: 7\n")
    for entry in run_sweep(project, project / "sweep", ["path_b"], workers=1):
        print(entry.params["path_b"], entry.objective_score)
```

```text
0 2.0
50 3.0
100 4.0
```

Each of two backbone planes carries 100 on its first path and `path_b` on its
second, in each direction, against an offer of 100 each way. The largest scale
is therefore `2 * (100 + path_b) / 100`.

The same project then runs a short search with the mock backend:

```console
$ netlab autoresearch run build/dcbb --backend mock --max-experiments 3 --workers 1
exp_001  path_b=50  success  score=3
exp_002  path_b=100  success  score=4
exp_003  path_b=100  cached  score=4
Run completed. Status: completed
```

To compare two designs from published run records, see the
[DC–BB study](experiments/dc_bb_interconnect/README.md).

## Development

```bash
make check-ci
```

Run the gate with a NetGraph build that provides the NetLab-Model front end.
It checks formatting, lint, types, in-process model runs and metrics from published
records. See the [fixture inventory](tests/data/README.md) and
[metric verification guide](dev/METRICS_VERIFICATION.md).

In Superset, `bash .superset/workspace.sh setup` creates a `venv`, installs the
development dependencies and copies missing untracked `.env` files from the root
checkout. The Run button executes `make check-ci`.

To test local checkouts of NetGraph, NetGraph-Core and NetLab-TopoGen:

```bash
bash dev/check_ngraph_integration.sh /path/to/NetGraph /path/to/NetGraph-Core /path/to/NetLab-TopoGen
```

Replace the paths with your checkouts. The script builds Core and runs checks in
a temporary environment. It saves source revisions, dependency versions and
results under `build/ngraph-integration/`.

[Changelog](https://github.com/networmix/NetLab/blob/main/CHANGELOG.md) · [MIT license](https://github.com/networmix/NetLab/blob/main/LICENSE)
