# NetLab local workspace

The workspace opens models and saved results in your browser. The browser,
command line and Python work with the same model files, records and plans.

## Start with Shared duct

[Install NetLab](../README.md#install) on macOS or Linux, then run `netlab ui`.
It copies the Shared duct example to a new project under `~/NetLab Examples`
and runs its three designs. When it finishes, choose **Open the results** to
see the study. If the example cannot be copied, the workspace opens the
current directory and reports the reason. With `--no-browser`, open the
printed session URL in a current browser. Ctrl-C in the terminal ends the
session.

The file name and arrow in the header open the project menu. Note the
`results-…` folder shown before `plan.json`. For example, if the header
shows `results-d8c530d3972050e1/plan.json`, keep the entire
`~/NetLab Examples/shared-…/` project folder, including those results and
`shared.yaml`, `upgraded.yaml` and `rerouted.yaml`. To reopen the example later, run `netlab ui PROJECT` with
that project folder and select the original `plan.json` in the header menu.

### See what the cut does

From the study, open the header menu and choose **1.run.json** from that
original results folder. This is the `shared` design. In **Results**, open
**Any one cable (1)** for `duct-cut` and select **duct**. The **Loss** tab
shows the demand from DC1 to DC2. **Without failures**, **Delivered** and
**Lost** show 80, 0 and 80 Gb/s. The demand name, `sync`, is in the link's
tooltip. Under **Links**, **Failed links (2)** lists `a` and `b`. Both links
use the same duct, so a single cut takes them both out.

### Try a bypass on a copy

Open the header menu, choose **../** to go up from the results folder and
select **shared.yaml**. Open **YAML** and find `north-route` and
`south-route` to see where both refer to `duct`. On a narrow screen,
switch between **Outline** and **YAML** using their tabs.

Change `south-via: south-route` to `south-via: bypass` in the single-line
`vars` mapping. In the
file menu, choose **Save a copy** and name it `my-bypass.yaml`. Choose
**Run**. In the new result, open **Any one cable (1)** and select **duct**
again. **Loss** shows 0% and **Nothing is lost**. Choose **Links** →
**Compute loads**. The load table shows 80 Gb/s on DC1 → PoP2 and PoP2 → DC2,
each with a capacity of 100 Gb/s. The demand now goes through the southern
route even with the duct cut.

### Compare the three original designs

The copy has its own results folder and its own `1.run.json`. In the header
menu, go back through **../**, enter the original results folder noted
above and select **plan.json**. Under **Results**, choose **Study**.

In **Overview**, **Average available bandwidth (BAC area)** shows 0%, 0%
and 100% in the order `shared`, `upgraded`, `rerouted`. Doubling the
capacity leaves both links exposed to the cut. Moving the southern route
to the bypass gives the demand a route that survives the cut. Change
**Baseline** to `rerouted` to see how the other designs compare with it.
On a narrow screen the variants are stacked vertically, with the baseline
first. **Distribution** shows how values vary across cases and what share
of cases falls below a chosen limit.

### Find the rows behind the comparison

Choose **Tables** from **Study**. Select **Cases**, set **Question** to
**duct-cut · duct-down** and choose **Group by** → **design**. The six cases
form three groups. On a narrow screen, close **Group by** and scroll
horizontally within the table to see **design**.

Select the underlined **100%** in the **Delivery** column of the
`rerouted` group to see its two rows with and without the cut. To explore
the data, filter on a column, group rows by a field, or use **Pivot by**
to show values in separate columns. **CSV** exports the selected table in
the displayed order.

## Use the same answers in the CLI and Python

Run these commands from the example project folder that contains
`shared.yaml`. Use `netlab check shared.yaml` to validate the saved model
and `netlab run my-bypass.yaml` to publish your edited copy. In Python,
`netlab.preview` takes a `ModelJob`. Pass `source` to preview a draft and
use `netlab.views.preview_topology_view` to read its effective network.
[Preview a draft in Python](../docs/python.md#preview-and-grant-inputs).

Use the record for the `shared` row of the original plan as `RECORD`.
`netlab inspect RECORD` reads its summary.
`netlab --json inspect RECORD --question /duct-cut --case 1` reads its duct
failure and includes the topology. Case positions start at zero within the
question. In Python, use `case_view(read_run(path)["duct-cut"], 1)` or
`summary_view(read_run(path))`.
[Inspect saved results](../docs/cli.md#inspect-and-compare-saved-results).

In CLI and Python comparisons, the percentages in Overview correspond to
`bac.area` values of 0, 0 and 1. The `delivered` metric is the healthy
delivery, 80 Gb/s in each design. Set `study_dir` to the original results
folder. When a plan first appears, use `shasum -a 256 "$study_dir/plan.json"`
and keep the first field of the output separately as `plan_sha256`.

```bash
netlab --json compare "$study_dir/plan.json" "$study_dir"/*.run.json \
  --plan-sha256 "$plan_sha256" --input shared.yaml --input upgraded.yaml \
  --input rerouted.yaml
```

In Python, pass those same inputs and the saved digest to `netlab.read_plan`,
then pass the checked plan and all its records to `netlab.compare`.
[Save the plan digest and compare after restart](../docs/study_plan.md#save-the-study).

To export the Cases groups from the CLI, save the following as `table.json`.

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
exact fractions. In this example, the CSV headings give the units. Import
name columns as text in spreadsheets.
[Export the underlying rows](../docs/cli.md#export-the-study-tables-and-cases) ·
[Call the screen views from Python](../docs/python.md#read-study-tables-and-case).

## Reopen or share a result

Use `netlab ui PROJECT` for a project directory, `netlab ui MODEL.yaml`
for a model, or `netlab ui RECORD.run.json` for a saved run. The server
listens on loopback and prints the session URL.

Open the project folder to keep the inputs alongside the results. After
selecting a plan in the header menu, choose **Study** or **Tables** to see
its rows. The workspace checks records against the plan's publication
receipts. To check the original inputs, open the plan with those inputs and
the separately saved plan digest in the
[CLI or Python](../docs/study_plan.md#compare-after-restart).

A model outside the opened folder is unavailable to the workspace. For
example, after opening a single `results-…/1.run.json`, its source
`shared.yaml` is one folder above, so you may see **On disk unavailable**.
Open the whole project to check the source on disk. In **Model**, use
**Libraries and results…** in the header menu to choose library files and
external results. Open the project folder to make these choices. When a
single `.recipe.yaml` or `.recipe.yml` file is open, its steps can read
the file inputs they name within the recipe's folder.

The address carries the current screen and selection within the session.
It can include a record `revision` to keep that view attached to the same
saved answer. If the record has been replaced, choose **Show current records**
to open the current version. To share the answer, send the saved record.
For a study, include its plan and the records it names. Use `content_sha256`
from `netlab --json inspect RECORD` to identify a published record. The
source digest identifies the model text used for a calculation.

The workspace and `netlab screens` cache checked summaries in
`~/Library/Caches/netlab` on macOS, or under `$XDG_CACHE_HOME/netlab` or
`~/.cache/netlab` on Linux. A missing summary is rebuilt from its record.

## Limits

| Operation | Workspace limit |
| --- | --- |
| Solve | 60 seconds by default per row, one worker and 3 GiB per row |
| Recipe build for a run | 30 seconds by default per row, 600 seconds with a map from Census data |
| Draft build | 10 seconds by default |
| Source in the editor | 2 MiB; a larger file is checked and run as it is |
| Open a run record | 60 seconds and 3 GiB |
| Read a study or its tables | 300 seconds and 12 GiB |

Studies run one row at a time by default. You can run up to six rows at once.
`netlab ui --solve-seconds 3600 --build-seconds 600 --rows-at-once 6` sets the
highest allowed deadlines and number of concurrent rows. If the study
description is too large to start in the workspace, narrow the study or use
`netlab run MODEL`. The [model row limit](../docs/cli.md#raise-the-row-limit)
also applies to drafts and studies.

Case and Run load their figures separately from the map. When a network is
too large to draw, Case offers the network link table and Run offers the loss
table. Tables shows results one page at a time. CSV exports the selected
rows in a separate response. If a view exceeds its response limit, narrow
the selection or read the record in Python.

A cancelled study keeps rows it has already published. If the browser loses
its connection during a save or a run, reopen or refresh the project and check
the files and publications before retrying.

## Follow Timed outage

Install `'netlab[sim]'` to run time questions. NetLab can read saved time
answers without the simulator.

In the header menu, choose **Timed outage** to open and run a separate
project. Open the new `results-…` folder and choose **1.run.json**. If the
record is still being written, use **Read the folder again** once it is ready.
Under `timed` in **Results**, open **Runs (1)** and choose **Run 0**. In
**Time**, choose **1 s – 3 s**, or enter the two bounds in **From** and **To**
and choose **Show interval**. The selected interval loses 4 Gb. Scroll to
the rows under **Events** and choose **1 s · Outage starts for link wire**
to open **Case** at that moment. Over the whole run, forwarding settles
at 3 s.

To reproduce the example in the CLI, create a separate record with
[`netlab run --loads`](../docs/time_runs.md#time-runs). Then use
`netlab --json inspect build/time/timed_outage.run.json --question /timed --timeline 0 0`
to read the first run of the first time study. In Python, use
`timeline_view(read_run(path)["timed"], 0, 0)`. Set `netlab.TimeSelection`
before running to keep delivery, link loads or forwarding tables.
[Choose and read time outputs](../docs/time_runs.md#read-the-results-in-python).
