# A study in one file

Use `netlab run FILE` to build and solve, `netlab check FILE` for a preview,
or `netlab build FILE --save-model built.json` to export a single model.
Each run or build saves its records and any plan in a [new results
directory](cli.md#run-authored-models) unless you specify `--output-dir`.
All three commands accept the same documents. Use `--input PATH` for each
dependency when checking a file. For run and build, the first such grant
restricts input access to the named sources and granted paths.

Start with [two nodes and one question](examples/study/two-nodes.yaml).
The reader also accepts a [repair over time](examples/study/repair.yaml),
a [capacity sweep](examples/study/capacity.yaml) and a
[recipe with two designs](examples/study/inline.yaml). This example reads
the delivered traffic for each capacity.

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

The example offers 12 Gb/s and varies the link capacity over 8, 10 and 16 Gb/s.
Read `study.jobs` once per pass. It generates a fresh row for each combination
in file order, with the last axis varying fastest. Check every row before
publishing a plan. The file reader returns the parsed `document`, its `sha256`,
the registered `steps` and the report `settings`. Preview uses the same input
grants and size limits. An expanded job holds an in-memory start and recipe.
Each expanded job carries the path and digest of the study. Use
`netlab.run_jobs(study.jobs, steps=study.steps)` to check the source again
at publication. The resulting batch includes a plan when metrics are selected.
Pass the same grants to the executor. Supply edited bytes as `source=` for
a preview under the original file name.

The CLI writes `NAME.plan.json` beside the run records for each source with
metrics. In a directory, each study uses its own grid. The JSON reply then
contains `data.rows` and `data.studies`. For one file, read `data.plan` and
the optional `data.comparison`. Without a baseline each completed row
contains its own `readings`. Keep the CLI's plan digest independently.
Use `read_plan(path, inputs=paths, expected_sha256=digest)` with the study
and its dependencies to check the plan and the captured study revision.
With no grants or digest, `read_plan(path)` inspects only the saved structure.

Rows can intentionally produce identical models. When they do, the summary
prints a `Same model` line for each group of row names in plan order. In JSON,
`data.comparison.same_model_rows` and `data.summary.same_model_rows` list
the groups, for example `[["capacity-1", "capacity-3"]]`. For `check` or
a run without a comparison, look in `data.same_model_rows`. The field is
omitted when there are no matches. Equality uses the SHA-256 of the compact
model document. Equal metric values alone do not establish model equality.

## Declarations and steps

Write the starting model at the root. The optional `recipe` is a nonempty
list of one-step mappings. Insert model sections after the objects they need
exist. For example, after generating nodes A and B, use the following step.

```yaml
recipe:
  - add:
      demands: {d: {source: A, destination: B, rate: $rate}}
      questions: {placed: {type: placement, demands: d}}
```

A name may be introduced only once per section. Rules append in order.
Alternatively `- add: {file: questions.yaml}` reads the declarations from
a file relative to the study. Its bytes count as a step input. The file
reads only its own `vars`. To vary which file a row uses, write
`- add: {file: $source}` and assign paths to `source`.

The start and inline `add` use the same Model grammar. Local expansion columns
continue to bind their references. A row variable with the same name is a
binding conflict. Model supplies whole values and keeps definitions needed by
patterns such as `'b[$k]'` where they first enter the model. Unrelated row
variables do not affect earlier step digests.

In ordinary step parameters, including file paths, `$name` as a whole value
supplies a typed value once. Write `$$name` for the text `$name`. Keys,
parts of strings and the contents of referenced files are left untouched.
File permissions are checked on each resulting path.

## Coordinates and readings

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

A list axis supplies one variable and coordinate. Use distinct finite scalar
values. For instance, `[8, 8.0]` repeats the same number. Booleans and
strings remain distinct from numbers. A mapping supplies the variant name as its coordinate and assigns
the variables inside that variant. A variant may override a common value.
Each variable assigned on an axis needs a value in every variant or a
default in `vars`. Axes must be nonempty and cannot assign the same variable.
Each variable assigned by an axis must be read in at least one variant
that assigns it. Whole values in the start, inline declarations, address
patterns and step parameters count. An unused common default is allowed.
A list in common `vars` is one value.

Select [study readings](studies.md) with the report fields, including
`metrics`, `bw_levels`, `reliable_bw_level` and `shared_through`. Write the
comparison as a one-entry `baseline` mapping. The settings expose its axis
and value separately. Supply `bw_levels` only when selecting `bac` or
`draw_losses`, `campaign` or `campaign_field` only when selecting `campaigns`,
`maintenance_plan` only with `maintenance` and `health_policy` only with
`health`. If the question has several of these parts, name the one to measure.
`netlab check` refuses a study that does not.

Generated pairs require an explicit `shared_through`. Write
`shared_through: start` for a common starting model when the first step
may differ. This corresponds to `shared_through=None` in Python. Otherwise
name the last shared step. It must occur exactly once. The word `start`
is reserved here. To require a custom step named `start` as well, use
`shared_through: {step: start}`. During `check`, `run` and `build`, NetLab
compares the start and every shared step as soon as both rows of a pair
are built. A row can start solving while its counterpart is still building.
The first mismatch stops the run. Previously published rows remain on disk,
and the command does not write a new plan.

A sweep can omit the baseline to measure
each row separately. Use `report_for(model)` with a completed model to
resolve omitted question and failure study names. Without metrics it
returns `None` and you can read the results directly. Name questions and studies explicitly
when several match. For formal comparisons specify `claims`, `family` and
`significance`. Without claims the comparison is descriptive, and `significance`
sets the interval of the [shares of draws](uncertain_demand.md).

## Repeat a comparison

When a study names metrics and a baseline, `run` and `build` compare the
published rows using the settings declared in that file. Each worker checks
its record against the plan, measures it and prepares its row summary.
`--jobs` also limits the number of workers during comparison.

For example, run the capacity sweep and keep the SHA-256 printed on the
`Plan` line. Set `PLAN_SHA256` to that value for the second command.

```bash
netlab run docs/examples/study/capacity.yaml --output-dir out --jobs 2
netlab compare out/capacity.plan.json out/capacity-*.run.json \
  --plan-sha256 "$PLAN_SHA256" --input docs/examples/study/capacity.yaml --jobs 2
```

Add an `--input` for each step file when there are dependencies. The plan
retains the selected questions, metrics, baseline and any claims, family
and significance level. Both commands use those settings directly.
