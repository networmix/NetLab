# Save and reopen a study

A study plan records what a study was meant to compare: its models, the settings of
every row, the metrics and the claims. NetLab fixes all of this before it solves a row,
and adds a digest of each record when the record is published. With the saved plan, you
or somebody else can later check that the records answer the declared study, and repeat
the comparison.

`netlab run` and `netlab build` write a plan for every file that [declares a
study](study_file.md#read-the-results). A study without metrics still has a plan with
its rows, coordinates and record digests, so the folder opens as a study. To compare
those rows, give Python's `compare` a report with metrics, an axis and a baseline. That
comparison is descriptive. The CLI uses the report saved in the plan.

## Save the study

1. Define the [report](studies.md#what-a-report-can-read) and pass `readings(report)` to
   each `ModelJob`. Give every row its coordinates, such as `{"design": "shared"}`.
2. Run `batch = run_jobs(jobs, report=report, inputs=files, plan_path="study/plan.json")`,
   where `files` lists the paths of the models and of everything that they are built from.
3. Keep `batch.plan_sha256`, the SHA-256 of the plan as 64 hexadecimal digits.

Keep the plan, all records and the original files at their paths, and store the digest
apart from them. The digest is what shows later that nobody has replaced the plan.
Without `plan_path` nothing is saved while the batch runs, and `write_plan(path,
batch.study)` saves the plan afterwards and returns its digest.

## Finish an interrupted study

NetLab saves the plan with all rows of the study before the first record, and replaces it
as a whole with the digests of the records while they are published. If you cancel the
batch or press Ctrl+C, the last write has every record. If the process is killed, the plan
can lack the digests of the last records, because NetLab spends at most about a twentieth
of the time on these writes. Such records read as not published.

The folder opens as a study, for example with 1 of 2 runs, and `compare` refuses the plan
as unfinished. To finish the study, run the same jobs again with the same `plan_path`,
`overwrite=True` and `previous={"shared": Path("study/shared.run.json")}`, which names
the records that are there. NetLab takes their answers over if the model and the packages
are the same.

## Replace files

Neither function replaces an existing file by default. With `overwrite=True`, a new
record can take the place of one that an earlier plan refers to, and that plan can no
longer be compared. If `run_jobs` also has the `plan_path` of the old study, the new plan
replaces the old one before the first record. The old study is then gone, also if the new
one is interrupted, and records that are left of it read as not published. To keep it,
choose another folder.

The [NetLab skill](../skills/netlab/SKILL.md) has a complete script for the three
[models of the README](../README.md#run-and-build-models-from-the-command-line). It
saves the study in one run and checks it in another. The duct cut gives `bac.area` 0 for
the shared design, 0 for the upgraded one and 1 for the rerouted one. The claim about
the rerouted design therefore shows a gain of 1, but it stays `not established`, because
one pair is not enough for a test.

## Compare after restart

Compare the files that the skill's script has written, with the saved digest in place of
`DIGEST`:

```bash
netlab --json compare study/plan.json study/shared.run.json \
  study/upgraded.run.json study/rerouted.run.json \
  --plan-sha256 DIGEST --input plans/shared.yaml --input plans/upgraded.yaml \
  --input plans/rerouted.yaml
```

Without `--json` the command prints the median of each metric by variant, the [healthy
load](studies.md#read-the-result) beside `BAC` and `BW@`, and the claims. Python's
`compare` opens record paths in worker processes. In a script, call it inside the
main guard:

```python
from netlab import compare, read_plan
from netlab.views import summary_text, summary_view

if __name__ == "__main__":
    plan = read_plan("study/plan.json", inputs=files, expected_sha256=digest)
    result = compare(plan, paths, processes=2)
    print(summary_text(summary_view(result, rows=plan.rows, report=plan.report)))
```

`files` are the original paths and `paths` those of the records, which are read two at a
time here. Instead of paths you can pass runs that are already open, as a mapping by row
name. For a plan created by the [local workspace](../ui/README.md#compare-variants-in-a-study),
save its SHA-256 when the workspace publishes it.

The metrics and claims come from the plan. The comparison checks that

- the plan has the digest that you gave;
- there is a record for every planned row and no other. This includes refused rows,
  which can leave a claim not established, with the reason. Passing only the successful
  records is an error;
- each record has the digest that the plan kept when the record was published, and holds
  the planned model;
- the original files, including those that build steps read and external tables, still
  have the planned contents. Rows that share a file must have used the same version of
  it.

After a change to an input, a new record that matches the new input does not match the
old plan. Declare and run a new study for it.

Permission to read the files is separate from the digest. Name every original file in
`inputs`, or with `--input`, or the comparison refuses to read it. Without `inputs` and
without a digest, `read_plan(path)` only checks the structure of the plan and opens its
report, its rows and the digests of its records. It does not read the original files. To
open a single record, use `read_run` or `netlab inspect`, which need neither the
originals nor the plan.

### Open an incomplete study

Use `read_study` with a saved plan, its directory or a list of publication paths.
With a plan, it lists every row in plan order. A checked publication whose digest
matches the plan is `ready` if the run completed. A missing file is `missing`.
Foreign, damaged and refused publications have status `refused`. Each unavailable
row carries a human-readable `reason` and a structured `issue` with its rule.

```python
from netlab import compare, read_study

if __name__ == "__main__":
    study = read_study("study/plan.json")
    for row in study.rows:
        if row.reason:
            print(row.row, row.reason)
    result = compare(study)
```

By default a saved plan looks for its publications in the same directory. To
provide the files explicitly, pass `records=paths` or `records=paths_by_row`.
Extra files that do not match a row appear in `study.unassigned`. Each `ready`
row gives the path and checked revision. The comparison omits pairs that need an
unavailable row, and shows its reason next to the missing readings. To make the
declared claims, open the pinned plan with `read_plan` first, then pass that plan
and the publication paths to `read_study`. Both a plain plan file and a list of
records give descriptive comparisons. A list of records needs named rows with
coordinates and an explicit `report`.

## Run a row again

Rows of a plan that was read from a file can be inspected and compared, but not run. The
plan of a batch in the same process, `batch.study`, can run a row again under a new
output path if its files still build the planned model. A recipe with your own steps
needs their definitions again. NetLab refuses the row if its inputs have changed, if the
plan does not retain its model or sources, or if the row was refused the first time. In
these cases, and to change a row, submit a new job with the original inputs.

## Format

Plans have the format `netlab-plan/4`. A plan in another format cannot be read, so run
the study again to replace it. For a file that a recipe step of a study reads, the plan
keeps the path as written, with variables replaced, and the path that it led to.

The plan also records the row limit that each model was checked with. If a job used the
default limit and the current default is lower, `read_plan` refuses the plan.

If several rows start from the same model and share their first recipe steps, NetLab
builds the common part once. The step definitions, their parameters, the files, the row
limit and the versions of the packages must be the same. Each row still records all its
steps, with a duration of zero for those that it reused.
