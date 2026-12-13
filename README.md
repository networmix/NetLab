# NetLab

NetLab runs [NetLab-Model](https://github.com/networmix/NetLab-Model/blob/v0.3.0/README.md)
questions in Python. [NetGraph](https://github.com/networmix/NetGraph/blob/v0.28.0/README.md)
answers static questions. The optional [NetLab-Sim](https://github.com/networmix/NetLab-Sim/blob/v0.2.0/README.md) engine answers
`loss_over_time`. NetLab reads its `netlab-run/2` records to report how much
traffic survives failures, how far paths detour and what equipment costs
and consumes.

## Install

Use Python 3.11 or later in a virtual environment of its own. To install the command:

```bash
python -m pip install netlab
```

The command also installs NetGraph (`ngraph`),
[NetLab-TopoGen](https://github.com/networmix/NetLab-TopoGen/blob/v0.9.0/README.md)
(`netlab-topogen`) and the other dependencies from PyPI.
[pyproject.toml](https://github.com/networmix/NetLab/blob/v0.8.0/pyproject.toml) lists their supported versions.

ipSpace's `networklab` package installs a command of the same name, so use separate environments for the two tools.

The examples use files from the [release source](https://github.com/networmix/NetLab/tree/v0.8.0).
From the repository root, create a development environment. The `dev` extra
includes TopoGen's geography dependencies for the hose traffic test.
The `sim` extra supplies NetLab-Sim for type checking and time questions.

```bash
python -m venv venv
source venv/bin/activate
python -m pip install -e '.[dev,sim]'
```

Run the commands below from the repository root. Save Python examples
that start workers as scripts and run them with Python.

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

A placement line gives NetLab-Model's verdict for each study. It counts
draws for a drawn study and judged cases for an exact study with more
than one judged case. The healthy reference of a drawn study is judged
even when no draw lands on it. When it breaks a bound, or the study has no
draws, the line reports the healthy verdict and the draw counts separately, as in
`violated in the healthy reference (all 4 draws held)` or
`held in the healthy reference (0 draws)`. A question with several studies
gets one clause for each failure set and maintenance state. A maximum-scale
line gives the answer and, when more than one case is judged, the case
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
[verdicts in a model study](https://github.com/networmix/NetLab/blob/v0.8.0/metrics.md#verdicts-in-a-model-study).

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
pipeline to supply your own steps. Reading a saved geography works with
the base installation. For Census generation, gravity traffic or hose
traffic, run `python -m pip install 'netlab-topogen[geography]'`.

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
unfinished row. See [time runs](https://github.com/networmix/NetLab/blob/v0.8.0/docs/time_runs.md) for running one model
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

In the example, case 1 cuts one of two equal-cost branches. The installed
forwarding still sends half of the 10-unit offer to that branch, so only 5
arrive. With no `names` selection, NetLab runs all questions in dependency order.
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
A maximum-scale question searches multiples of its `resolution` up to
the optional `up_to` limit. To change a drawn study's `seed`, pass the model returned by
`model.with_seed(question, seed)` to `run_model`. For a `ModelJob`, pass its
document as shown in [Time runs](https://github.com/networmix/NetLab/blob/v0.8.0/docs/time_runs.md#repeat-a-drawn-time-question-with-several-seeds).

The in-memory `RunRecord` retains the model, settings, selected outputs,
elapsed time and ordered question records. Each question record has its own
elapsed time and one of three statuses. `answered` carries the attached
answer. `refused` carries the rules, messages and locations supplied by the
module or engine. `not_answered` names missing inputs, such as a prior
answer that was refused. Neither issue interrupts an independent question,
and neither counts as a numeric answer. An invalid question selection keeps
its located refusal on the run record and starts no question.

To answer `loss_over_time`, install the `sim` extra. See [Time runs](https://github.com/networmix/NetLab/blob/v0.8.0/docs/time_runs.md)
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
The [two-site study](https://github.com/networmix/NetLab/blob/v0.8.0/experiments/two_site/study.py) builds two WAN variants
from one source and publishes their placement and capacity results.
A published job records the effective model and what its answers depend on.
To repeat the calculation from a published record, see
[Repeat a recorded run](https://github.com/networmix/NetLab/blob/v0.8.0/dev/ARCHITECTURE.md#repeat-a-recorded-run).
Set `price_equipment=True` on the `ModelJob` to publish exact CAPEX and power totals
from the model used by the worker.
Set `outputs={"reference_cost": True}` on the job to publish NetGraph's
path cost reference for each computed placement. Each row gives the least
cost of a healthy path that obeys transit restrictions and exclusions.
Failures and drains do not affect this reference.

For a scale search, use `outputs={"edge_flows": True}` to read the best
placement's flows. Requesting `loads` for that search reports
`unpublishable-output` at `<outputs>`. Requesting `cost_distribution` for
installed forwarding replay reports `engine-refused` at the question.
NetLab can still answer independent questions.

Each answered question's observation is the `netlab-answers/2` document
NetLab-Model projects for it; see
[run records](https://github.com/networmix/NetLab/blob/v0.8.0/dev/ARCHITECTURE.md#run-records) for provenance, the reuse key
and metrics on the published observations.
`netlab.metrics.model` reads a record's placement bandwidth, worst scale and
equipment totals; see
[verdicts in a model study](https://github.com/networmix/NetLab/blob/v0.8.0/metrics.md#verdicts-in-a-model-study).

For several variants or repeats, [write a study in Python](https://github.com/networmix/NetLab/blob/v0.8.0/docs/studies.md).
The report selects readings and pairs rows by their coordinates.

## Read and compare metrics

A [study](https://github.com/networmix/NetLab/blob/v0.8.0/docs/studies.md) declares the questions and metric versions its
jobs must record. Use `netlab.measure` with one published record to read
delivered bandwidth, maximum scale, availability, equipment rates and latency
stretch. Use `netlab.compare` with the planned rows and their records to
measure every row and test named comparisons between matched rows.
Unavailable readings carry a reason.

For individual records, `netlab.metrics.model` provides bandwidth, equipment
and verdict readings. See the [metric reference](https://github.com/networmix/NetLab/blob/v0.8.0/metrics.md) for what each
reading measures and [failure policies](https://github.com/networmix/NetLab/blob/v0.8.0/docs/failure_law.md) for putting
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

The `mock` backend reads its proposal seed from `config.yml` and needs a
range for every numeric parameter. A proposal is a YAML mapping with a
single key, `params`, whose value maps parameter names to proposed values.
The backend may enclose it in one YAML code block. Every
YAML file of a project, and every proposal, is read under NetLab-Model's
reading rules. A duplicate key, a scalar that YAML 1.1 and 1.2 read differently
(`012`, `on`, `4e1`) or a `null` is refused with its file (or the response),
line and column, and so is a value of another type than its field takes (a flag
as a range bound or a default, text as a list of enum values, a list as a
`reading`, a `generator` that is not a function). The files `init` writes and
the mock's proposals quote every text, so a question or value `'4e1'` stays
text.

For each candidate it evaluates, NetLab runs all the model's questions
and publishes a job record under `results/`. This `objective.yml` maximizes
the `scale` question in [the two-plane model](https://github.com/networmix/NetLab/blob/v0.8.0/tests/data/models/mini_dcbb.yaml).

```yaml
direction: maximize
primary_metric: scale_a
metrics:
  scale_a: {reading: max_scale, question: scale}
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
candidate that exceeds the timeout is logged with the stage that ran out.

The default backend, `mock`, works offline. Given the same project and
prompt, it repeats its proposal. With unchanged inputs, running three
experiments and then two more gives the same proposals as running five.

In Python, import `load_project` from `netlab.autoresearch.project`,
`SeededMockBackend` from `netlab.autoresearch.backend` and
`AutoResearchRunner` and `RunConfig` from `netlab.autoresearch.runner`.
Then call `AutoResearchRunner(RunConfig(load_project(path), SeededMockBackend())).run()`.
`load_project` makes the directory absolute, so a later change of the working
directory leaves the project location unchanged.

On resume, NetLab rebuilds `best_hypothesis.yml` from the log. It retries
any pending notes update before the next proposal. If the save fails
again, NetLab names the file and stops with the update still pending.
When reopening a project, NetLab checks the project inputs, installed
packages and reflection interval against the log. Before each run it checks
that successful, infeasible and cached candidates still use the same model,
recipe and declared input files. The log's `inputs` identify the model
as written by NetLab-Model
(`model document`), the recipe in step order (`recipe`) and each file's
bytes (`file <path>`). Reordering steps or routes can invalidate a result.
If a worker reads different file contents from those recorded at
submission, the candidate gets no score.

NetLab checks each JSON entry in `experiment_log.jsonl` and the notes
logs in `memory/` on read and before writing. A repeated key, invalid
field type or nonfinite number stops the run. The error identifies the
file and line for a damaged entry. Integer parameters are checked without
conversion to floats, so even `10**309` is reported as out of range
for a parameter bounded by 0 and 4.

A sweep runs every value of one parameter with the others at their defaults
(`netlab autoresearch sweep DIR --param NAME --output OUT`), or every pair of
values of two (`netlab autoresearch cross-sweep DIR --params A B --output OUT`).
Use enum values or an int range. Write integer bounds and steps as integers.
Both `1.0` and `1.0000000000000001` are refused.
`--processes N` runs up to N points at once. On resume, a sweep checks the
inputs of points marked `success`, `infeasible` or `validation_error` and
keeps those entries. It retries the remaining points, including timeouts.

Run this example with an empty or absent `build/dcbb` directory. To resume
an existing sweep, call `run_sweep` on the existing project.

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
[DC–BB study](https://github.com/networmix/NetLab/blob/v0.8.0/experiments/dc_bb_interconnect/README.md).

## Development

```bash
make check-ci
```

This checks formatting, lint, types, model runs and metrics from published
records. CI installs `.[dev,sim]` so Pyright can resolve NetLab-Sim and
the time tests run. See the [fixture inventory](https://github.com/networmix/NetLab/blob/v0.8.0/tests/data/README.md) and
[metric verification guide](https://github.com/networmix/NetLab/blob/v0.8.0/dev/METRICS_VERIFICATION.md).

`make dev` installs `.[dev,sim]` in `venv` and sets up pre-commit hooks.
In Superset, `bash .superset/workspace.sh setup` installs the same extras
and copies missing untracked `.env` files from the root checkout. The Run
button executes `make check-ci`.

To test local checkouts of NetGraph, NetGraph-Core and NetLab-TopoGen:

```bash
bash dev/check_ngraph_integration.sh /path/to/NetGraph /path/to/NetGraph-Core /path/to/NetLab-TopoGen
```

Replace the paths with your checkouts. The script builds Core and installs
`.[dev,sim]` with the selected NetGraph checkout. The temporary environment
installs the selected TopoGen checkout with its `geography` extra and
installs NetLab-Sim for type checking and time questions. The script saves
source revisions, dependency versions and results under `build/ngraph-integration/`.

[Changelog](https://github.com/networmix/NetLab/blob/v0.8.0/CHANGELOG.md) · [MIT license](https://github.com/networmix/NetLab/blob/v0.8.0/LICENSE)
