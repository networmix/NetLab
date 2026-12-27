# NetLab local workspace

The workspace opens models and saved results in your browser. The browser,
command line and Python work with the same model files, records and plans.

## Install and open

[Install NetLab](../README.md#install) on macOS or Linux, then run `netlab ui`.
It copies the Shared duct example to a new folder under `~/NetLab Examples`,
runs its three designs and opens their study. If the example cannot be copied,
the workspace opens the current directory and reports the reason.

Use `netlab ui PROJECT` for a project directory, `netlab ui MODEL.yaml` for a
model, or `netlab ui RECORD.run.json` for a saved run. The server listens on
loopback and prints the URL of the session. With `--no-browser`, open the
printed URL in a current browser. Ctrl-C in the terminal ends the session.
Install `'netlab[sim]'` to answer time questions. NetLab can read saved time
answers without the simulator.

## Edit and check a model

From the Shared duct comparison, choose **Files** → **shared.yaml** and open
**Model**. In the outline or in **YAML**, find `north-route` and `south-route`.
Both contain the physical segment `duct`, so a cut there can take out two
logical links.

In YAML, set `vars.south-via` to `bypass`. Choose **Save a copy**, give it a new
name such as `my-bypass.yaml`, then run its questions. In the new result, the
`duct-cut` case delivers all 80 Gb/s through the southern route.

Use `netlab check shared.yaml` to validate the saved source and
`netlab run my-bypass.yaml` to publish the edited model. In Python,
`netlab.preview` takes a `ModelJob`. Pass `source` to preview a draft and use
`netlab.views.preview_topology_view` to read its effective network.
[Preview a draft in Python](../docs/python.md#preview-and-grant-inputs).

## Inspect a saved run

In **Results** for the Shared duct study, choose the `duct-cut` question and
open the failed case of the `shared` design. The cut takes links `a` and
`b` out together. The `sync` demand loses all 80 Gb/s in that case.

Use the record for the `shared` row of `plan.json` as `RECORD`, usually
`results-…/1.run.json` in the packaged example. `netlab inspect RECORD`
reads its summary. `netlab --json inspect RECORD --question /duct-cut --case 1`
reads the same failure and includes the topology. Case positions start at
zero within the question. In Python, use
`case_view(read_run(path)["duct-cut"], 1)` or `summary_view(read_run(path))`.
[Inspect saved results](../docs/cli.md#inspect-and-compare-saved-results).

## Follow a run over time

Choose **Files** → **Timed outage** to open a separate example. Open the
`timed` answer in **Results**, choose its run and select 1 s to 3 s on the
**Run** graph. The link is down for 2 s and the demand loses 4 Gb. **Run** shows loss
and events in an interval. Open **Case** for a network view at a selected
moment. A record gives the measured window and whether forwarding settled.

To reproduce the example in the CLI, create a separate record with
[`netlab run --loads`](../docs/time_runs.md#time-runs). Then use
`netlab --json inspect build/time/timed_outage.run.json --question /timed --timeline 0 0`
to read the first run of the first time study. In Python, use
`timeline_view(read_run(path)["timed"], 0, 0)`. Set `netlab.TimeSelection`
before running to keep delivery, link loads or forwarding tables.
[Choose and read time outputs](../docs/time_runs.md#read-the-results-in-python).

## Compare designs in a study

Open the Shared duct study again and select `duct-cut`. **Delivered under
failures** shows 0%, 0% and 100% in the order `shared`, `upgraded`,
`rerouted`. Doubling the capacity still leaves both links in the cut duct.
Moving the southern route to the bypass keeps enough capacity for the
entire demand. Set **Baseline** to compare the other designs against it, or
select a value to open its cases.

In CLI and Python comparisons, those percentages correspond to `bac.area`
values of 0, 0 and 1. The `delivered` metric is the healthy delivery,
80 Gb/s in each design. From the example folder, use its `shared.yaml`,
`upgraded.yaml` and `rerouted.yaml` as inputs and all the records in the
result folder that contains `plan.json`. Set `study_dir` to that folder and
`plan_sha256` to the digest you saved at publication. For a plan the
workspace creates, use `shasum -a 256 "$study_dir/plan.json"` when it first
appears and keep the first field of the output separately.

```bash
netlab --json compare "$study_dir/plan.json" "$study_dir"/*.run.json \
  --plan-sha256 "$plan_sha256" --input shared.yaml --input upgraded.yaml \
  --input rerouted.yaml
```

In Python, pass those same inputs and the saved digest to `netlab.read_plan`,
then pass the checked plan and all its records to `netlab.compare`.
[Save the plan digest and compare after restart](../docs/study_plan.md#save-the-study).

## Find the rows behind a reading

Open the Shared duct `plan.json` from **Files**, then go to **Results** →
**Tables**. Choose **Cases**, `duct-cut` and **Group by** → **design**. The six
case rows give three groups, one per design. **CSV** exports the grouped
rows in the selected order.

To export the same groups from the CLI, create a request in a new
`table.json` and pass the plan and all its records:

```json
{
  "table": "cases",
  "selection": {"question": "duct-cut"},
  "include_axes": true,
  "group_by": ["coordinate:design"],
  "format": "csv"
}
```

```bash
netlab screens table "$study_dir"/*.run.json --plan "$study_dir/plan.json" --request table.json
```

In Python, use `netlab.views.ScreenStudy.from_runs` with the records and
`table_view` with the same selection and grouping. Use JSON or Python for
exact fractions. CSV carries decimal values and puts units in the column
headings. Import name columns as text in spreadsheets.
[Export the underlying rows](../docs/cli.md#export-the-study-tables-and-cases) ·
[Call the screen views from Python](../docs/python.md#read-study-tables-and-case).

## Reopen a saved study

Open a folder with its `plan.json` or `*.plan.json` and `*.run.json` files.
The workspace checks records against the plan's publication receipts. To bind
the original inputs, open the plan with the inputs and the independently kept
digest in the [CLI or Python](../docs/study_plan.md#compare-after-restart).
If a record changes on disk, reopen it to use the new revision.

File names distinguish run records, plans, model sources and recipes. Keep the
`.run.json` suffix for a record, and use `.recipe.yaml` or `.recipe.yml` for a
recipe. When you open a single recipe, the workspace grants read access to the
input files named by its steps within its folder. Open the project folder to
choose libraries, external results, or other inputs.

The workspace and `netlab screens` cache checked summaries in
`~/Library/Caches/netlab` on macOS, or under `$XDG_CACHE_HOME/netlab` or
`~/.cache/netlab` on Linux. A missing summary is rebuilt from its record.

## Share what you see

The browser address carries the selected screen and its state within the
session. To share the underlying answer, send the saved record. For a study,
include its plan and the records that it names. Use `content_sha256` from
`netlab --json inspect RECORD` to identify the record used for a reading.

## Limits

| Operation | Workspace limit |
| --- | --- |
| Study | Up to 32 rows, one at a time by default |
| Solve | 60 seconds by default per row, one thread and 3 GiB per row |
| Recipe build for a run | 30 seconds by default per row, 600 seconds with a map from Census data |
| Draft build | 10 seconds by default |
| Source in the editor | 2 MiB; a larger file is checked and run as it is |
| Open a run record | 60 seconds and 3 GiB |
| Read a study or its tables | 300 seconds and 12 GiB |
| Checked JSON response | 4 MiB for ordinary views, 32 MiB for Study |

CSV uses its own response and has no JSON size limit.

`netlab ui --solve-seconds 3600 --build-seconds 600 --rows-at-once 6` sets the
highest allowed deadlines and number of concurrent rows. Use
`netlab run MODEL` for a larger study. The
[model row limit](../docs/cli.md#raise-the-row-limit) also applies to drafts and
batches. A view that exceeds its response limit reports a refusal. Narrow the
selection or read the record in Python.

A cancelled batch keeps rows it has already published. If the browser loses
its connection during a save or a run, reopen or refresh the project and check
the files and publications before retrying.
