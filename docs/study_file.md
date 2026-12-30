# A study in one file

A study file is a model with two optional sections. `recipe` lists the steps that build
the rest of the model, and `study` says which values to vary and what to measure. NetLab
runs one row for each combination of the values and compares the rows if the file names
a baseline. A file without these sections is an ordinary model with one row.

The three commands `netlab check`, `netlab run` and `netlab build` accept the same
files. `check` builds every row and lists its questions without solving anything. `run`
and `build` also solve the rows and save the records and the plan of the study in a [new
results directory](cli.md#run-authored-models), or in the one that you name with
`--output-dir`. `netlab build FILE --save-model built.json` also writes the finished
model of a file with a single row.

Four examples show the forms that a file can have:

- [two nodes and one question](examples/study/two-nodes.yaml);
- [a repair over time](examples/study/repair.yaml);
- [three values of a link capacity](examples/study/capacity.yaml), compared with the
  first one;
- [a recipe with two designs](examples/study/inline.yaml) at two traffic rates.

## Declarations and steps

Write the starting model at the root of the file. The `recipe` is a nonempty list, and
each entry names one step with its parameters. The built-in step `add` inserts sections
of a model, for example demands between nodes that an earlier step has generated:

```yaml
recipe:
  - add:
      demands: {d: {source: A, destination: B, rate: $rate}}
      questions: {placed: {type: placement, demands: d}}
```

A name can be added to a section only once. Rules are appended in order. The sections
can also stand in a file of their own, `- add: {file: questions.yaml}`, with a path
relative to the study. Such a file counts as an input of the step and reads only its own
`vars`. To let each row use another file, write `- add: {file: $source}` and give
`source` the paths as its values.

In the start and in an inline `add`, `$name` works as in any model. The columns of a
local expansion still bind their own references, so a variable of the row must not have
the name of such a column. Definitions that an address pattern such as `'b[$k]'` needs
are kept in the model from the step where they first appear. Other variables of a row do
not change the digests of earlier steps.

In the parameters of the other steps, including file paths, `$name` is replaced if it is
the whole value, and it keeps its type. Keys, parts of a string and the contents of the
files that a step reads are left as they are. Write `$$name` for the text `$name`.

## Coordinates and readings

In this example a link reads `$cap`, a placement with draws reads `$seed`, and a
failure policy reads `$cuts` for the list of failures in a mode.

```yaml
vars: {cuts: []}
study:
  vars:
    seed: [11, 12]
    design:
      Small: {cap: 8}
      Large: {cap: 20, cuts: [{links: ab, any: 1}]}
  metrics: [delivered]
  baseline: {design: Small}
```

Each entry of `study.vars` is an axis, and the rows are all combinations of the axes,
with the last axis varying fastest. This file has four rows. A row is named after the
file and its number, such as `study-3`.

An axis with a list, such as `seed`, varies one variable, and its values are the
coordinates. They must be distinct strings, booleans or finite numbers. `[8, 8.0]` is
refused, because both are the same number. An axis with a mapping, such as `design`,
names its variants and gives each one values for any number of variables. The name of
the variant is the coordinate. An axis cannot be empty, and two axes cannot assign the
same variable.

The `vars` at the root hold defaults, which a variant can override. A variable that some
variant assigns needs a value in every variant of its axis or a default. It must also be
read somewhere: as a whole value in the start, in an inline declaration or in a step
parameter, or in an address pattern. An unused default is allowed. A list in the root
`vars` is one value and not an axis.

The other fields of `study` are those of a [report](studies.md#what-a-report-can-read),
such as `metrics`, `bw_levels`, `reliable_bw_level`, `claims`, `family` and
`significance`. The comparison is written as a `baseline` with one axis and one of its
coordinates. Without a baseline each row is measured on its own, and without claims the
comparison is descriptive.

You can leave out the names of the question and of its failure study if only one of each
fits the metrics. If several fit, name them. A metric that reads one part of a time
question needs the same: name the `campaign` or `campaign_field` for `campaigns`, the
`maintenance_plan` for `maintenance` and the `health_policy` for `health` if the
question has several. These fields, and `bw_levels` for `bac` or `draw_losses`, are
accepted only together with their metric. `netlab check` finds all of these errors.

### What two rows of a recipe share

If the file has a recipe and compares its rows, it must say how much of the recipe a row
shares with its baseline. Name the last step that both have in common, such as
`shared_through: sizing`. The step must occur exactly once in the recipe. If the first
step may already differ, write `shared_through: start`. In Python this is
`shared_through=None`. A step of your own that is called `start` is written
`shared_through: {step: start}`.

The start and every shared step must give the same result in both rows. A variable that
the starting model reads therefore cannot differ between them, and has to move into a
later step. `check`, `run` and `build` compare the two as soon as both are built, while
one of them may already be solving. The first difference stops the command. Rows that
were already published stay on disk with the plan of the unfinished study.

## Read the results

For each declared study, `run` and `build` write `NAME.plan.json` beside the records. A
file declares a study if `study.vars` gives its rows coordinates or `study` has any
other field. `study: {}` and `study: {vars: {}}` leave no plan. The plan keeps the rows,
the source text and the report settings, including the selected questions, metrics,
baseline and claims. For a study with metrics and a baseline, the command compares the
checked readings once every row has a publication and at least one row completed.

The `Plan` line of the output gives the SHA-256 of the plan. It names this one
publication: the plan has the receipts of the records, and a record has the time and the
threads of its run, so another run gives another digest. The study itself is named by
`job.study.sha256`, the digest of its source file, which every row of the plan has.

You can repeat the comparison later from the saved files. It checks every record against
the plan and the plan against the digest, so keep the digest apart from the results. Run
the capacity example, set `PLAN_SHA256` to the printed value and compare again:

```bash
netlab run docs/examples/study/capacity.yaml --output-dir out
netlab compare out/capacity.plan.json out/capacity-*.run.json \
  --plan-sha256 "$PLAN_SHA256" --input docs/examples/study/capacity.yaml
```

If the steps read files, add an `--input` for each. [Save and reopen a
study](study_plan.md) explains what the comparison verifies.

In the JSON reply for one file, `data.plan` describes the plan and `data.comparison` the
comparison. Without a baseline, each completed row has its own `readings` instead. For a
directory, each file is a study with its own rows, `data.rows` lists all rows and
`data.studies` the studies.

Different coordinates can give the same model, for example if a sizing step rounds two
values to one. The output then has a line `Same model` with the names of these rows. In
JSON, `same_model_rows` lists the groups, such as `[["capacity-1", "capacity-3"]]`, in
`data.comparison` and `data.summary`, or in `data` itself for `check` and for a run
without a comparison. The field is absent if there are none. Models are the same if the
SHA-256 of their compact documents is equal. Equal results do not show that.

## Read a study file in Python

`read_study_file` reads and checks a file. This example solves the rows one by one and
prints what each link capacity delivers of the 12 Gb/s that are offered:

```python
from pathlib import Path
from netlab import run
from netlab.study_file import read_study_file

study = read_study_file(Path("docs/examples/study/capacity.yaml"), output_dir=Path("out"))
for job in study.jobs:
    model = study.preview(job)
    report = study.report_for(model)
    assert report is not None
    result = run(model, workers=1, outputs=job.outputs, time_outputs=job.time_outputs)
    answer = result[report["placement"]].answer
    print(job.coordinates, answer.studies[0].leaf_value("delivered", 0))
```

```text
{'cap': 8} [8]
{'cap': 10} [10]
{'cap': 16} [12]
```

`study.jobs` builds the jobs as you read them, so each pass gives new ones. The object
also has the parsed `document`, its `sha256`, the `settings` of the report and the
registered `steps`. `preview(job)` builds the model of a row, and `report_for(model)`
completes the report with the names of the question and the failure study, or returns
`None` if the file names no metrics. To preview edited text under the name of the
original file, pass it as `source=`.

After resolving two rows' report selections, `netlab.compare_report_selections`
returns `None` if they match or an `Issue` if they differ. Pass the original study
source as bytes and its name, together with the row name and coordinates of the
selection being checked, so the issue points to that row's choices.

To save the results, call `netlab.run_jobs(study.jobs, steps=study.steps)`, with
`plan_path=` for the plan. The batch
contains a plan if the file [declares a study](#read-the-results). Each job carries the
path and the digest of the file, and the rows fail if the file has changed in the
meantime. If you limited the inputs of the reader with `inputs=`, pass the same value to
`run_jobs`.
