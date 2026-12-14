# Run and build models from the command line

Run these examples from the NetLab source tree with the [development
environment](development.md) active. The inputs come from the
[model fixtures](../tests/data/README.md).

## Run authored models

`netlab run MODEL_OR_DIR --output-dir OUT` answers questions in an authored
NetLab-Model file or in a directory of models. A directory contributes its
immediate `.yaml`, `.yml` and `.json` files, except recipe files and
`*.run.json` records. Repeat `--question SELECTOR` to select the same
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

## Read verdicts

For each model, the command prints the record path and a line for each
answered placement question with a bound and each maximum-scale question.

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
A search that reaches its `up_to` or offer-range limit with a fit
prints `scale at least` with its lower bound and stop reason.
The `two_sets` question of `tests/data/models/backup_path.yaml` prints this line.

```text
two_sets: scale 28/25 (worst: case 1 under mb-down, link mb down); scale 28/25 under mb-down; scale 5/4 under mc-down
```

A placement question with `max_delay` extends its verdict line. For a study
with more than one judged case and positive offered traffic in at least one
judged delay group, the verdict line names the first case and group with the
smallest share of offered traffic within its time limit. The `ny-chi-10ms` question of
`tests/data/models/delay_bound.yaml` prints this line.

```text
ny-chi-10ms: violated in 3 of 8 cases (worst: case 3, physical NYC-ATL down, physical NYC-CLE down, physical NYC-PIT down; 0 of 80 Gb/s for ny-chi within 10 ms)
```

If every multiple fits in every judged case and the question has no `up_to`,
the command reports a refusal and exits with code 1. A violated bound is an
answer and does not change the exit code. See
[verdicts in a model study](../metrics.md#verdicts-in-a-model-study).

## Build and run generated models

`netlab build RECIPE_OR_DIR --output-dir OUT` generates models with TopoGen
and answers all their questions. Give it one `NAME.recipe.yaml` or
`NAME.recipe.yml` file, or a directory containing such files. Recipe files use
the same YAML reading rules as model files. The file's `recipe` is a nonempty
list of TopoGen steps. Start from an empty document or set `model` to a
path or an inline starting document. Paths in the
recipe, including the starting model and step input files, are relative to
that recipe file. If a built-in or external step's result is refused, the
record lists the model places followed by the step's entry in the recipe file.

This recipe starts from the supplied placement model in `tests/data/models`.

```bash
mkdir -p build/cli/recipes
cat > build/cli/recipes/metro.yaml <<'YAML'
physical: {A: {attrs.kind: metro}}
YAML
cat > build/cli/recipes/metro.recipe.yaml <<'YAML'
model: ../../../tests/data/models/placement_diamond.yaml
recipe:
  - geography: {file: metro.yaml}
YAML
netlab build build/cli/recipes/metro.recipe.yaml --deadline 15 --output-dir build/cli/records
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

The available steps are `geography`, `geography_from_census`, `sites`,
`site_links`, `traffic`, `sizing`, `ports`, `wiring` and `equipment`.
Pass `steps` to Python's `run_jobs` to supply your own step registry.
Reading a saved geography works with the base installation. For Census
generation, gravity traffic or hose
traffic, run `python -m pip install 'netlab-topogen[geography]'`.

## Published records and exit codes

Both commands publish one atomic `NAME.run.json` per row. The name comes
from the filename without `.recipe.yaml` or `.recipe.yml` for a recipe,
and without the final extension for a model. Duplicate names, an empty
input directory and overlapping inputs and outputs are usage errors
(exit 2). `--jobs N` limits concurrent tasks (default 1). The optional
`--deadline SECONDS` starts with each worker task and applies separately
to building and answering.

Each row is published when it finishes, including refusals and timeouts.
A completed row can have both answered and unanswered questions.
`read_run` checks the record and exposes each outcome with its status
and any reason. The command exits with 0 when all rows complete and
answer every question they run, or 1 for an unsuccessful row, an
unanswered question or an incomplete time window. A violated bound is
a completed answer. Ctrl-C exits with 130
and preserves published records, including any previous record for an
unfinished row. See [time runs](../docs/time_runs.md) for running one model
with several draw seeds.
