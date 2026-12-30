# NetLab local workspace

The workspace opens in your browser. You draw or generate a network there, ask
questions about it and follow each answer from its summary down to one link in one
failure. It works on ordinary NetLab files, so the command line and Python read the same
models, records and plans. Everything stays on your machine.

- [Start with the Shared duct example](#start-with-the-shared-duct-example)
- [Make a model of your own](#make-a-model-of-your-own)
- [Follow a failure over time](#follow-a-failure-over-time)
- [Compare variants in a study](#compare-variants-in-a-study)
- [Large networks and studies](#large-networks-and-studies)
- [Reopen and share results](#reopen-and-share-results)
- [The same answers in the CLI and Python](#the-same-answers-in-the-cli-and-python)
- [Limits](#limits)

Point at a name on the screen to read what it means. **Help**, the `?` in the header,
explains the pages and the metrics.

## Start with the Shared duct example

[Install NetLab](../README.md#install) on macOS or Linux and run `netlab ui`. It copies
the example to a new project under `~/NetLab Examples`, runs its three variants and opens
in your browser. With `--no-browser` it only prints the address of the session. Ctrl-C in
the terminal ends the session.

Two links, `a` and `b`, carry 80 Gb/s from DC1 to DC2 over different routers. In the
variant `shared` both links run through the same duct. `upgraded` doubles the capacity of
the links, and `rerouted` moves `b` to a bypass.

Choose **Open the results** when the runs have finished. **Overview** has a column for
each variant. **Average available bandwidth (BAC area)** is 0% for `shared` and
`upgraded` and 100% for `rerouted`: twice the capacity does not help when one cut takes
both links, and a separate route does.

To see the cut itself, open the menu at the file name in the header and choose **Browse
files and folders**. The results are in a folder, which the menu lists as `results-…/`, or,
once the workspace has read its records, by the model and the time of the run, such as
`shared.yaml, 30 Dec, 13:44`. Open this folder. It has a record for each variant,
`1.run.json` to `3.run.json`, and the plan of the study, `plan.json`. The menu lists them by
model and time as well, and the plan also under `shared.yaml`. The tooltip of an entry gives
its path. Open the entry of `1.run.json`. The results have a tab for each kind of failure
and begin with the first that lost traffic, **One cable fails (1)**. Choose **duct** in the
list. The page of this case shows the network with the cut:

- **Loss** says that the demand from DC1 to DC2 delivers 0 of 80 Gb/s, because no path is
  left;
- **Links** lists `a` and `b` as the failed links.

Now repair the design. Go up with **../** in the file menu, open `shared.yaml` and choose
**YAML**. In `vars`, change `south-via: south-route` to `south-via: bypass`, choose
**Save a copy** in the file menu and name the copy `my-bypass.yaml`. **Run** solves it and
opens the results, where no failure loses traffic any more. Choose **One cable fails (1)**
and **duct** once more: **Compute loads** under **Links** shows the 80 Gb/s on the way over
PoP2, on links of 100 Gb/s.

The file menu also has other examples, among them outages over time, a maintenance gate,
a backbone with two planes and a network generated from a recipe. Each opens as a project
of its own.

## Make a model of your own

Run `netlab ui PROJECT` with the directory that is to hold your models. **New model** in
the file menu offers three ways to begin:

- **Draw on the map**: find a city or click the map to add a place with nodes, and drag
  from one place to another to connect them.
- **Paste a list** of links in CSV or GML, with coordinates of the nodes if you have
  them. NetLab says how many nodes and links it has read and asks for a capacity where
  the list has none.
- **Generate in steps**: metros and roads, sites, links, a traffic matrix, capacity,
  routers, optics and ports. The map comes from a file or from Census data of the United
  States. A map from Census data and a traffic matrix by gravity or random hose need the
  packages of `'netlab[geography]'`. Install them before you start the workspace.

If you prefer to write the model as text, choose **YAML** above the outline.

The outline on the left has all parts of the model and a `+` to add one. The drawing, the
panel of the selected object, the page **Settings** and the text show the same file. A
change in one of them appears in the others, and your comments and the order of the file
stay.

NetLab checks the model after every change and shows a problem at the field that caused
it. During the check the status line shows the elapsed time, and the previous drawing stays
usable in muted colors, while the counts in the outline and the lists of objects wait for
the new one. If you press **Run** during the check, the run starts when the check has
succeeded. Pressing it again cancels this, and so does an edit, a change of variant or an
error in the draft.

In a comparison, **Run** waits only for the variant on the screen. NetLab goes on to check
the others, and the status line shows how many are done. The metrics of a study need the
same question and the same failures, by name, in every variant. **Run** is off when two
checked variants differ in this, and the study itself checks each variant once more.

The sample in **Paste a list** makes a good first model:

1. Choose **Paste a list**, then **ARPANET, 1971**, and **Create**. The map shows 18
   nodes and 22 links.
2. Add **Between every pair of nodes** to **Traffic** and enter 306 as the **Rate**. This
   is the total in kb/s, the unit of the list.
3. Add **Any one link** to **Failures** and **Lost traffic** to **Questions**.
4. Choose **Run** and give the file a name.
5. The results list the 22 failures with the greatest loss first. After the failure of
   BBN-2 – RAND, 22.4% of the traffic is lost, because the links that remain are too
   small. Choose it to see the network without this link.

**Save** keeps a model that still has errors, so you can stop at any point. Only a model
without errors runs.

## Follow a failure over time

The answer above describes the network when all routers have adapted. To see what happens
until then, choose **Simulate** on the page of the failure.
**Simulate** above the list of failures does the same for all 22 at once, and the list then
has the loss during convergence beside the loss after it.

A simulation needs to know how long it takes to detect a failure, to compute new routes
and to install them. If the model does not state these times, the dialog asks for them
and proposes examples. A note marks each value that comes from the model or that you have
entered. If you replace an expression such as `$wait`, the note also says how many runs of
the study this changes. The dialog lists the lines of the file that will change. **Save and
simulate** writes them and runs the model, and **Undo** restores the file.

With the proposed times, the failure of BBN-2 – RAND loses up to 30.9% of the traffic for
12 s and then the 22.4% that you have already seen. Move the marker on the time axis to
see the paths, the loads and the forwarding tables at any moment.

A question over time can also describe a whole series of failures, repairs and planned
work. Choose the example **Timed outage** in the file menu, and **Results** when it has
finished. The question has only one run, so the page of this run opens at once. The link is
down from 1 s to 3 s, and 4 Gb are lost. The page gives the times of so short a run in
milliseconds. In the table of events, choose the time **1,000 ms** to limit the page to the
interval until the repair, or the event **A – B down** to open the network at that moment.
[Time runs](../docs/time_runs.md) explains these questions.

## Compare variants in a study

A study runs one model with different values and compares the answers by metrics. Take the
ARPANET model from above and ask how much of its traffic survives a random failure of a
link, at 150 kb/s and at 306 kb/s:

1. Open the question and enter 100 as **Random cases** and 1 as **Random seed**. Each run
   then draws 100 failures instead of taking every link once.
2. Open the demand, choose **Vary between runs** in the `⋯` menu beside **Rate**, then
   **New list of values**, and enter `150, 306`. If several fields change together, name
   the variants and give each field a value for every name.
3. Under **Metrics**, choose **Not set** and then **Available bandwidth**. The full check
   of the displayed variant supplies the choices. **Use suggested metrics** applies the
   compatible suggestions together. Study compares its default readings when you leave
   the metrics empty.
4. Choose **Random seeds** with the `+` beside **Compare** and accept the seeds 1 to 5. This
   needs a question that draws something at random.
5. **Run 10** starts one run for every combination and opens **Study** at the end.

Use **Variant** to choose which network the editor draws. The list and the run count
are available while the selected variant is still being built.

At 150 kb/s the network delivers everything after any of the failures. At 306 kb/s the
average available bandwidth is 94%, and in 90% of the cases about 80% of the traffic or
more arrives. These are medians of the five seeds.

**Overview** has a column for each variant. **More metrics** shows every metric that the
study has, such as the bandwidth at 90%, and **Baseline**. If you choose a baseline there,
the other variants also show their ratio to it, calculated from the pairs of runs with the
same seed. A pair whose baseline is zero has no ratio, and the cell says how many such
pairs there are. The other tabs depend on what the study asks. The last three are links
under **More metrics**:

| Tab | Shows | Needs |
| --- | --- | --- |
| **Cases** | The failures of a variant, how often each was drawn and what it loses | A question with failures |
| **Demands** | The demands by the traffic that they lose on average | A question with failures |
| **Equipment** | Cost and power by part | Equipment with prices and the metric **Cost and power** |
| **Distribution** | A metric over all cases, and the share of the cases that miss a limit | A question with failures or drawn demand |
| **Loss** | The failed elements by the traffic that was lost with them | A question with failures |
| **Growth** | How far the traffic can grow, and which links limit it | A question **Traffic growth limit** and its metric |

A study can vary more than the axis that **Compare** names. If it varies the design and
the traffic, and you compare the designs, each design has a run for every traffic. A
number of one run then has the traffic beside its variant, such as `design Small · load
high`: the readings in **Overview**, the largest loss in **Cases**, **Demands** and
**Loss**, the cost of a run in **Equipment**, and the page of a case or a run that you
open from the study or from **Tables**. Only the axes in which the runs differ are named,
and the seed is one of them: `design Small · load high · seed 2`.
If you choose one value of the traffic beside **Compare**, all the runs have it, and it is
not repeated.

**Tables** leads from a number to the rows behind it. It has tables for cases, demands,
runs and link loads. You can filter and sort a column, group the rows, set one dimension as
columns with **Pivot by**, and download the result as CSV. In the Shared duct example,
group **Cases** of `duct-cut · duct-down` by **design**: 100% in the row of `rerouted`
leads to its two cases, with and without the cut. The link **Tables** beside **CSV** on a
tab of Study opens the source rows for the question, variant and seed chosen there. The two
can count differently: **Demands** in Study takes the largest loss among the cases with a
positive weight, while **Tables** also counts the case without failures, whose weight can
be zero.

On **Cases**, the number of draws says whether it comes from all seeds of the variant or,
while some runs have no answer, from how many of its runs. For a question over time, the
share of the lost traffic names the period of the run. If the sources or the destinations
of a demand have failed, its traffic is excused and does not count as lost. **Most traffic
excused in one case** links to the case with the largest such amount, and the CSV has the
number of this case and its run. **Overview** has the largest amount of each variant in the
row **Most traffic excused**, or **Most volume excused** for a question about time.

While a study is running, its pages show the runs that are ready. If you stop it, the
finished runs stay.

### See what a change of the network gives

To compare two versions of a network, run the same study on both. In the ARPANET study,
choose **Save a copy** in the file menu, raise the **Capacity** of the links ILLINOIS –
MIT and ILLINOIS – UTAH from 50 to 100 kb/s in the copy and run it. Then open the first
study and choose the second under **Compare with**.

**Overview** says what differs between the networks, here `capacity of 2 links`, and
**Differences by row** names the runs. Below each median stands that of the second study,
with the difference of the first study from it in brackets. The larger links help at 306
kb/s: **More metrics** says that in 90% of the cases 84.0% of the traffic or more arrives,
and 79.8% without them. At 150 kb/s nothing was lost before either. In the chart the
dashed curves are those of the second study. Below the comparison it has a table of its
own. **Its question** and **Its variant** appear when there is a choice.

On a shared axis, variants match by value and type. On different axes, the
second study's baseline is the initial reference when it has one in the
selection. Use **Its variant** to choose a single reference. Each median uses
its study's own samples, so compatible medians can be compared even when the
runs cannot be paired. A difference in loss also requires equal offered traffic.
The **Compare with** tooltip explains omissions and shows the amounts when
the traffic differs. See [comparison in Python](../docs/python.md#set-a-second-study-beside-the-first)
for how NetLab matches questions and checks readings.

If a plan has no metrics, the page shows the traffic that each run offers,
delivers and loses, without failures and in the worst case.

## Large networks and studies

Case and Run show their numbers before the map. When a network has too many objects to
draw, they offer a table instead: the links of the network in Case, and the losses in Run.
**Draw anyway** draws the map all the same. In Case, the search field finds nodes, links and
demands of the whole network, drawn or not. In Run, choose what to divide the loss by under
**Lost volume by**, for example **Demands**, and the list names those that lost traffic.

The **Link loads** table shows each direction of every link in the selected
cases. Load values come from the [recorded readings](../docs/cli.md#link-loads-in-a-record).
Open a single case to calculate its loads if needed. Filter the table by
case, variant or link if the workspace reports that the answer is too large.

The number of rows in a study is not limited. Free memory and processors
[decide](#limits) how many run at a time. If NetLab needs more than 15 seconds to list the rows of
a file, the workspace gives the `netlab run` command with which to run it. The records of
that run open here like any others.

## Reopen and share results

Every run gets a new `results-…` folder beside the model, and earlier results are never
replaced. **Results** opens with the newest ones of the open model, also in a later session.
If there are earlier ones, **Saved results** beside the tabs lists them all with the time and
the outcome. Without an open model, the page lists the saved results of the project. You can
also give `netlab ui` a project directory, a model or a record to open it.

The file menu lists folders first and sorts numbers in names by value, so
`line2.yaml` comes before `line10.yaml`.

The pages of a result name the model that was run in the header, and its tooltip has the
path of the record. From there you can go on to the model with **Model**, or press
**Run** to run it as it is now, with your changes if it is open in the editor. The
workspace finds the model by the path in the record. If you used `netlab run`, open the
directory in which you started the command. If you open a single record, the workspace
cannot reach the files around it, and the status line marks the source as **Unavailable**.
**Use the model of this run** beside it opens the model that the record keeps.

A model can use libraries and recorded forwarding tables from other files of the project.
Choose them under **Libraries and results…** in the file menu. If an input has changed
since a run, Results, Study and Case say so. They show the difference between the two
versions if the record has the text of the input. Each version can have up to 128 KiB, and
both together 4000 lines.

The address in the browser names what is on the screen: the record, the case or the run
over time, the moment, and in **Study** also the second study and the choices above the
tabs. It works as long as the session does. Its `revision` identifies the record, and
`versus_revision` that of the second study: if the file has been replaced, the page says
so and offers **Show new results**. If several runs over time followed the same
failure, an address with `run` opens exactly that run.

To share a result, send the record, and for a study the plan together with all of its
records. To prove later that a study is unchanged, keep the digest of its plan separately
and [compare with it](../docs/study_plan.md#compare-after-restart).

## The same answers in the CLI and Python

| In the workspace | Command | Python |
| --- | --- | --- |
| Checks while you edit | [`netlab check MODEL`](../docs/cli.md#check-a-source-before-running) | [`preview`](../docs/python.md#preview-and-grant-inputs) |
| **Run** | [`netlab run MODEL`](../docs/cli.md#run-authored-models) | [`run_jobs`](../docs/python.md#run-model-jobs-in-python) |
| Results and Case | [`netlab inspect RECORD`](../docs/cli.md#inspect-and-compare-saved-results) | [`read_run`, `RunExplorer`](../docs/python.md#explore-a-checked-run) |
| **Simulate** | | [`failure_over_time`](../docs/time_runs.md#follow-a-static-failure-over-time) |
| Study and its claims | [`netlab compare PLAN RECORDS`](../docs/study_plan.md#compare-after-restart) | [`compare`](../docs/studies.md#read-the-result) |
| Study, Tables, CSV | [`netlab screens`](../docs/cli.md#export-the-study-tables-and-cases) | [`study_view`, `table_view`](../docs/python.md#read-study-tables-and-case) |
| **Compare with** | [`netlab diff BEFORE AFTER`](../docs/cli.md#compare-two-runs-after-an-edit) | [`variants_view`](../docs/python.md#set-a-second-study-beside-the-first), [`diff`](../docs/python.md#compare-two-result-directories) |

The screens show rounded numbers. JSON and Python have the exact fractions.

## Limits

| Operation | Limit |
| --- | --- |
| Solving a row | 60 seconds by default |
| Building a row from a recipe | 60 seconds by default, or 600 seconds for a Census map |
| Text in the editor | 2 MiB. A larger file can still be checked and run as it is |
| Opening a record in Results or Case | 60 seconds and 3 GiB. Large records can use up to 12 GiB when memory is available |
| Reading a study or its tables | 300 seconds and 12 GiB. Reading an individual record for these views uses the same estimate by file size as Results and Case |

Set higher time limits when you start the workspace. The largest settings are
`--solve-seconds 3600` and `--build-seconds 600`. The latter also applies to drafts.
**Build the map** in a Census draft has a 12 GiB memory limit. In a run, the
build and solve of a row use the same row budget.

A study runs up to six rows together, by the [rule of `netlab
run`](../docs/cli.md#published-records-and-exit-codes): a few rows start, and more follow
once the first ones have shown how much memory they need. A row that is stopped because
free memory ran out is `queued` again. Use `--rows-at-once` to choose the number yourself.
On Linux, visible container CPU quotas also limit the processor budget.

When you press Run, NetLab sets aside 2 GiB for foreground work and what the open readers
of records may still take. It divides half of the remaining available memory among the
rows that start together. The default is at least 3 GiB per row, or 12 GiB for a row that builds a map from
Census data. These minima also apply when the system has no memory reading.
To replace the automatic budget, including its minimum, use
`netlab ui --row-memory-mib 8192`. In Python, import
`open_workspace` with `from netlab_ui.workspace import open_workspace` and
call `open_workspace(project, row_memory_mib=8192)`. When available memory
can be measured, NetLab refuses a run whose explicit total would exceed the
memory left after the reserve.

Each process in a run is capped at one row budget. The coordinator and workers
share the sum of the budgets for the rows that start together, or all available memory
if more rows can follow.
Exceeding either cap stops the run. Run releases the open record readers.
At least one Study or Tables reader keeps working,
and additional Study readers wait until memory is available. A record reader gets
at least 3 GiB, up to the estimate from the file size and the available memory, and
stops if it reaches its limit. The sealed result is staged beside the output and
removed after publication or a stop. A `.netlab-spool-…` folder may remain after
`kill -9`.

If the browser loses its connection while it saves or runs, reload the page and look at
the files before you repeat the action.

The workspace and `netlab screens` keep summaries of the records that they have read in
`~/Library/Caches/netlab` on macOS, and on Linux in `$XDG_CACHE_HOME/netlab` or
`~/.cache/netlab`. You can delete them at any time. They are made again from the records.
