# Search model variants

Sweep a fixed set of parameter values or let a proposal backend choose
candidates to evaluate against the same objective.

## Define the project

Write the goal for the proposal backend in `program.md`, the parameter
types (`int`, `float` or `enum`), ranges and defaults in
`hypothesis_template.yml`, and the scoring rules in `objective.yml`.
Choose one way to build each candidate.

- In `base_model.yml`, give each parameter a top-level `vars` entry. The
  model refers to each value as `$name`.
- In `config.yml`, set `generator: module:function` to a function that
  takes the parameters and returns a `netlab.autoresearch.candidate.Candidate`.
  It can supply a model document or a starting model and a TopoGen recipe.
  Set `steps: module:attribute` for the recipe's steps. Use fully qualified
  module names such as `package.module`. NetLab reports an empty or relative
  module name at the relevant field.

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

## Score candidates

For each candidate it evaluates, NetLab runs all the model's questions
and publishes a job record under `results/`. This `objective.yml` maximizes
the `scale` question in [the two-plane model](../tests/data/models/mini_dcbb.yaml).

```yaml
direction: maximize
primary_metric: scale_a
metrics:
  scale_a: {reading: max_scale, question: scale}
```

The readings are `max_scale` and `bandwidth_area` (`placement_bandwidth`'s
exact area) of a named question, and the priced `power` and `capex` of the model,
which turn on `price_equipment`. A `bandwidth_area` metric of a question with
several failure studies must name one, for example
`{reading: bandwidth_area, question: q, study: cut}`. NetLab locates a
missing name at the metric and refuses a study name shared by multiple
maintenance states. The area uses the whole distribution of delivery
across events. Constraints compare exact values (`>=`, `<=`,
`==`). Write a decimal limit such as `39.9999999999999999`, which stays
below 40, or a quoted fraction such as `"2/3"`. `040.00` is 40. An unquoted
`017` is refused because YAML reads it two ways. The bandwidth area uses
the exact share of healthy delivery for each event, capped at one.
A candidate that fails a constraint is
`infeasible`. The best feasible candidate is chosen on exact scores, with
ties going to the earliest candidate. A metric with no value, such as a
`max_scale` question where no scale fits, makes the entry a
`validation_error` with the reason. Before any candidate runs, the model built
from the default values, its recipe included, must resolve each selector
to one question of the required type. For example, `/night/grow` selects
the nested question and `'**/grow'` works if there is exactly one match.
An objective that reads one question as two types is refused.

## Start and resume a search

`netlab autoresearch init MODEL --output DIR` creates a template project that
maximizes the model's `max_scale` question (`--question` picks one of several).
Each number or single-line text in the model's `vars` becomes a parameter that
takes only its written value (an `int` or `float` with that value as both
bounds, or an `enum` of that text). Widen the ranges in `hypothesis_template.yml`.
`config.yml` gets `seed: 1`.
`netlab autoresearch run DIR` asks a backend for parameter values, runs and
scores each candidate and appends it to `experiment_log.jsonl`. Values that
already scored as feasible get a `cached` entry with their earlier score.
Every few scored entries, and when a new best
replaces an old one, the backend updates the notes in `memory/`. `--timeout`
limits both TopoGen recipe execution and the model job for each candidate.
The project's Python generator runs before these stages. The
start check builds the default candidate (its model file read, its recipe run)
in a worker within the same limit. A timeout in this check aborts the start. A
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
NetLab checks the actual build and solve file reads from the published run
against the digests taken at submission. If a worker reads different file
contents, the candidate gets no score.

NetLab checks each JSON entry in `experiment_log.jsonl` and the notes
logs in `memory/` on read and before writing. A repeated key, invalid
field type or nonfinite number stops the run. The error identifies the
file and line for a damaged entry. Integer parameters are checked without
conversion to floats, so even `10**309` is reported as out of range
for a parameter bounded by 0 and 4.

## Sweep parameters

A sweep runs every value of one parameter with the others at their defaults
(`netlab autoresearch sweep DIR --param NAME --output OUT`), or every pair of
values of two (`netlab autoresearch cross-sweep DIR --params A B --output OUT`).
Use enum values or an int range. Write integer bounds and steps as integers.
Both `1.0` and `1.0000000000000001` are refused.
`--processes N` runs up to N points at once. On resume, a sweep checks the
inputs of points marked `success`, `infeasible` or `validation_error` and
keeps those entries. It retries the remaining points, including timeouts.

## Sweep and search a two-plane model

Save the example as a Python script and run it from the NetLab source tree
with the [development environment](development.md) active and an empty or
absent `build/dcbb` directory. To resume an existing sweep, call `run_sweep`
on the existing project.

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

Run a short search with the mock backend on the same project.

```console
$ netlab autoresearch run build/dcbb --backend mock --max-experiments 3 --workers 1
exp_001  path_b=50  success  score=3
exp_002  path_b=100  success  score=4
exp_003  path_b=100  cached  score=4
Run completed. Status: completed
```

To compare two designs from published run records, see the
[DC–BB study](../experiments/dc_bb_interconnect/README.md).
