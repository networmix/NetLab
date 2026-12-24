# Save and reopen a study

A declared study records which models, settings and claims you meant to
compare. Before each solve it binds the row to its original files, coordinates,
parameters, build trace and effective model digests. Publication adds the
receipt. The run carries the effective model, including on a failed solve
after successful preparation. Plans use `netlab-plan/4`. Rerun the study
to replace a plan in another format. For a file used by a study recipe step,
the plan keeps both the path after variable substitution and the resolved
path of the file. In the
[shared-duct example](../README.md#run-and-build-models-from-the-command-line),
the sole failure gives bandwidth availability areas of 0, 0 and 1.
The bypass pair shows a gain of 1 in area and leaves the statistical claim
unestablished.

## Save the study

1. Define the [report](studies.md#what-a-report-can-read), then use
   `readings(report)` to set each `ModelJob`'s reading options. Give
   each row typed coordinates, such as `{"design": "shared"}`.
2. Submit `batch = run_jobs(jobs, report=report, inputs=files)`, where
   `files` grants the original models and their dependencies.
3. Use `digest = write_plan("study/plan.json", batch.study)` and save the returned
   SHA-256 (64 lowercase hex characters) separately. Retain the plan,
   every published run and the original source files. A cancelled batch
   with unpublished rows does not produce a complete plan.

Both publication calls require unused names by default. Explicit
`overwrite=True` can invalidate receipts in an earlier plan. The
[independent digest and input grants](#compare-after-restart) still
govern comparison.

The [external-client skill](../skills/netlab/SKILL.md) contains the full
Python script using the three `plans/` files from the README. It saves
and verifies the study in separate invocations.

## Compare after restart

In Python, pass those original paths to
`read_plan("study/plan.json", inputs=files, expected_sha256=digest)`. Pass the
record paths to `compare(plan, paths, processes=2)` to check two records
concurrently. You can also pass a mapping of already opened runs by row name.
The report comes from the independently saved plan. The checked run supplies
the model whose document and view digests must match the plan.
For directly named models, `compare` checks the original file against the
record. For recipe rows, it verifies the planned model through the plan's
SHA-256 and the digests of the original inputs. All rows that share a source
are checked against the same version. A plan that names different digests
for one authorized path or for two names of the same file is rejected before
any records are opened.
The plan also records the model's admitted row limit. If a reader has a lower
default limit than the one applied to an implicit-limit row, opening the plan
requires the original default or a higher default.

When several rows build the same start with the same initial recipe steps,
the build worker reuses the resulting model. The step definitions, ordered
parameters, granted file bytes, row limits and producer versions must match.
Each row retains its complete trace, including the input and output digest
of every reused step. Reused steps have zero build duration for that row.

For the files produced by the skill, replace `DIGEST` with the separately
saved SHA-256 and run:

```bash
netlab --json compare study/plan.json study/shared.run.json \
  study/upgraded.run.json study/rerouted.run.json \
  --plan-sha256 DIGEST --input plans/shared.yaml --input plans/upgraded.yaml \
  --input plans/rerouted.yaml
```

Without `--json`, the command prints the median of each metric by variant, the
[healthy load](studies.md#pairing-and-results) beside `BAC` and `BW@`, and
the claims. Python prints the same lines:

```python
from netlab.views import summary_text, summary_view

result = compare(plan, runs)
print(summary_text(summary_view(result, rows=plan.rows, report=plan.report)))
```

In the [local workspace](../ui/README.md#open-your-files-and-resume-a-study),
**Details** under the study shows the SHA-256 of its plan. Save it apart from
the project and pass it to `netlab compare` as `--plan-sha256`.

Comparison checks all planned rows, including refused rows. A refused
row remains evidence and can leave its claim unestablished with a reason.
Passing only the successful records is a membership error. Keep the
original paths and bytes, including build inputs and external tables.
Changing an input and generating a matching new record does not verify
the old plan. A file grant permits a read. The separate digest binds the
plan bytes to the copy you trusted when you saved it.

`read_plan(path)` checks the plan structure and opens its report, rows
and receipts without accessing any originals. When you supply grants or
an expected digest, grant every referenced input explicitly. A digest
grants no execution or write authority. Imported rows are available for
inspection and verification. Use `read_run` or `netlab inspect` to open a
run on its own without accessing the originals or launching a solve.

A local plan can rerun a row with a new output path when its source files
rebuild the planned model. Supply the original step definitions for a recipe
with custom steps. A row is refused if its model cannot be recovered from
those files or if it was refused in the original run. Submit a new job with
the authored inputs to change a row or rerun a model kept only in memory.
