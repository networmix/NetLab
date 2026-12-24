# NetLab local workspace

Open the shared-duct example to see why doubling link capacity leaves
DC2 without its 80 Gb/s after a cut, and how the bypass keeps it connected.

## Install and open

Use a current version of Chrome, Edge, Firefox or Safari. The browser must
support JSON modules with [import attributes](https://developer.mozilla.org/en-US/docs/Web/JavaScript/Reference/Statements/import/with)
(`with { type: "json" }`). The workspace needs this feature to load the
unit definitions at startup.

Install NetLab on macOS or Linux using the
[install instructions](../README.md#install). Then run

```bash
netlab ui
```

To run time questions, install `netlab[sim]`. The base installation can
open saved time evidence.

`netlab ui` prints a private loopback session URL and opens it in your
browser. Use `--no-browser` to open the full URL yourself. Ctrl-C in the
terminal ends the session. Project files stay on your machine.

## Work through a cut

1. With no path on the command line, NetLab starts a fresh editable
   **Shared duct** example and opens its study. Each variant takes a row as its
   run finishes. For question `duct-cut`, `shared` and `upgraded` lose 80 Gb/s
   in the cut and `rerouted` loses nothing. The line under the table gives the
   conclusion of the declared claim. Here it is not established, because only
   one matched pair is available.
2. Choose a number to see the rows it comes from. The table keeps the same
   records and filters, and each row leads to its case. Open **Case 1** of
   `shared`: 80 of 80 Gb/s are lost, because no path is left. The network under
   the sentence shows what failed.
3. Choose **Tables** to sort, filter and group cases, demands, runs and link
   loads yourself, and to download the rows as CSV. A filter accepts `<80` for
   a percentage, `=shared` for an exact value and any other text as a search.
4. Choose **Files** at the top. Expand **Project files** and open
   `shared.yaml`. In the **Split** view, enter `PoP2` in **Find topology
   objects** and choose **b (DC1 ↔ PoP2)** below the network. Choose **Go to via**, which selects
   `$south-via`, and type `bypass`. The next accepted preview shows the route
   changing from `south-route` to `bypass` while the model still has four
   links. Choose **Save**.
5. Open **Project files** again, check **Run shared.yaml**, close it and choose
   **Run batch**. Follow **Batch progress**, then choose **Open study**. The cut
   now loses nothing. **Cancel batch** stops unfinished work, and published
   records stay available. A refused or incomplete row gives its reason in the
   study. A violated bound is a completed answer.

Expand **Project location** in **Project files** and copy **Project path** to
reopen the same example later. **Examples** also offers **Timed outage** and
**Maintenance gate** for time questions, **Two-plane backbone** with parallel
links and a paired study, **Metro fibre recipe** with a local input, and
**Leaf–spine fabric** with a larger topology.

## Compare a case with recorded delivery

Open **Static and timed cut** from **Examples**. This example requires Sim to
run. The study opens and fills as the runs finish. Choose the question
`duct-timeline`.
Open the run of `rerouted` from **Tables**. It loses 10 Gb over the
measured window, and the run of `shared` loses 172 Gb.

**Traffic lost over time** has one bar for each interval of the record. Choose
a bar to see the network in that interval and the traffic lost there. The case
opens on the interval with the greatest loss. When the record also has a static
case with the same failure, offers and forwarding, the line under the bars gives
its answer and leads to it. For `rerouted` the static case loses nothing, so the
10 Gb are lost while forwarding still follows the old routes.

Open **Events over time** to see recorded outages, maintenance, tunnel
breaks and controller cycles. The case summary includes maintenance gate
decisions with their observed values and limits, any certified stability
start, and the measured interval when coverage is incomplete. Recorded events
are available even when delivery intervals were not saved. Use
`netlab inspect --question timed --timeline 0 0 RECORD` for directional load
series and forwarding table snapshots.

Saved records open with the base installation. To publish delivery
observations after an edit, select **Timeline delivery** when you run the batch.

## Share what you see

The address of each screen holds its question, filters, case and chosen
objects. **Copy link** copies it. Use it in another tab of the same browser
while the session runs. Once every row has finished, a link also names the exact
records. It keeps its answer after the next run. If its records are gone or
have changed, the page says so and offers **Show current records**.

To give the answer to another person, send the run file. For automation, read the
same case from the command line. The record's `content_sha256` identifies it.

```bash
netlab --json inspect RECORD --question duct-cut --case 1
netlab --json inspect RECORD --question duct-timeline --timeline 0 0
```

The [checked run explorer API](../docs/python.md#explore-a-checked-run) gives the
same evidence in Python.

## Edit and check a model

Open an authorized project folder with `netlab ui PROJECT`. You can also
open a single source with `netlab ui PROJECT/shared.yaml`. Open the folder
when you need libraries, recipe inputs, or a new model. **Project location**
shows the path to use when reopening the project.

To create a model, open the intended folder in **Project files**, choose
**New model**, and enter a file name. Expand **Save location** to check
the full destination before choosing **Save**. If the folder has changed,
return to the intended folder in **Project files**, check the location again,
and retry. The draft stays open.

An open source stays on the left while you choose the view beside it:
**Network** shows its preview, and **Run** shows batch progress and settings.
Changing the view keeps the draft, its selection and its check.
Drag the separator, or focus it and use the arrow keys, **Home** and **End**,
to change the width of the source. **Project files** closes when a source
opens; open it again from its summary and close it with **Escape**.

**Model**, **Split** and **Network** share one draft. **Network** shows its
preview across the work area in place of the chosen view. In Split up to 768 px
wide, one side shows at a time: **Show source** and the button named after
the chosen view switch it. **Find in text**
searches the whole draft, including folded text. **Find topology objects**
searches the whole model by name or endpoint.

**Preview** draws the network as **Case** does, without a failure: on a map if
the model has coordinates, otherwise in rows. **Layers** separates the links
from their routes. Choose a city or a site to see its inside. Choose a place, a
line or a route to list its objects, and an object to see its values and the
way to its text. A demand also shows its ends on the drawing. A node, a
building, a duct or a route lists the links through it, with their number and
capacity.
When the SDK can prove an editable source location, **Go to via** selects the
value in that draft.

With focus in **Source text**, press **Ctrl+F** (**Command+F** on macOS) to
open **Find in text**. Use **Enter** and **Shift+Enter** in **Find** for the
next and previous matches. Search is literal and **Match case** is optional.
**Ctrl+Z** (**Command+Z** on macOS) undoes an edit or a single **Replace all**.
Open **Outline** to choose a named section or field and return focus to its
source location. Use **Tab** to move among editor controls and the network
picker. A source location action moves focus back into the text.

Press **Ctrl+Space** in the text to request completions. YAML and JSON
offer a small set of documented field names and known references in context.
YAML uses indentation for section context, while JSON uses explicit
structure and inserts quoted names. Suggestions depend on what the current
text, accepted preview and file inventory can establish. The SDK still
checks the completed model and its inputs.

The editor reports local syntax while you type. NetLab checks the draft
automatically after editing or changing inputs. Until a draft is accepted, the
last valid network stays, dimmed and marked **Last valid network**, without its
counts and values. **Preview** retries the check. Follow any reported SDK
location to correct the draft. The preview compares an accepted draft with the
last accepted preview of that file when the selected inputs agree in
role and order. The drawing, the search and the counts cover the whole model.
In a large model the comparison covers only part of the objects, and a line
under the counts says how many it leaves out. The values of an object can then
show only part of a route or demand, as indicated next to them.

**Save** validates and writes the draft. **Run batch** runs the selected
saved revisions with their selected inputs. Set recipe dependencies explicitly.
The source panel and **Batch settings** show the same selected dependencies
for a file. If a selected dependency changes on disk, clear its checkbox
and select it again. If the main source changes, use **Reopen source**.
You can run all questions from an already saved file without first previewing it.

A file with a `study` section runs as a whole. Open it and choose **Run study**.
The file gives the rows, questions and metrics, so the batch settings keep
only its inputs and deadlines. **Previewed row** selects which row the network
shows. A study runs on its own, with up to 32 rows. Use `netlab run FILE` for
more. **Previous answer** shows the answer of the saved records beside the
source, with the version of the file that gave it.

Open a saved record from **Project files**. The study then shows the records
you opened, until you open other files or start a run. Opening a record or
another file asks before discarding an unsaved draft; changing the view does
not. Canceling or failing to open the record leaves that draft available for
editing. The line at the bottom names the file being opened and counts the
seconds. **Refresh files** in **Project files** lists the open folder again, for
example after a run from the command line has written a record there. While a
save, an open or a batch start is in progress, the view stays until it finishes.
A failed launch leaves earlier publications on disk.

For keyboard or browser automation, open **Source text** by its accessible
name and wait on the named **Source validation** status. Its
`data-preview-state` reports `pending`, `checking`, `accepted` or the current
failure state. `data-source-id`, `data-source-revision`, `data-draft-version`
and `data-preview-request` identify the checked draft. `data-object-ref` on
**Selected topology object** gives the typed identity of the selection.
Use **Save**, **Run batch** and **Batch progress** as separate actions and
observations. Use the record digest to verify a reopened publication, for example
`netlab --json inspect RECORD --question duct-cut --case 1`.

## Inspect a saved run

Open a published record with `netlab ui records/shared.run.json`, or select it
in an open project, and the study opens. It has a row for each
variant with its metrics. Choose a metric to see its distribution over the
failures. Type a limit or drag it to see the share past it, the kinds of failure
that take part, and each failed object with its worst case.

If the question has draws, **How often and how much does the network lose?** gives
for each variant the share of draws that lose traffic, the share of the volume lost,
what 90% of the draws deliver of their demand and how often each limit of the
question is broken. The study settings add intervals with `significance` and other
levels with `bw_levels`. Choose a priority to see its traffic alone, with the limits
that cover it. The curve and the kinds of failure below stay those of all demands,
and their headings say so.

If a question asks for the maximum scale, **Bottleneck** under the variants says
what holds the network with no failure. Rows that one boundary holds stand
together, with a line for each seed and a column for each variant. The number is
the scale that the row reaches. Choose it to see the capacity that is there, the
traffic that needs it at the next scale, and each corridor with its capacity and
what is in use at the scale reached. **Not established** means that no such
boundary was found. **The nearest boundary found** then shows the closest one,
which is not what stops the network. [What holds the maximum
scale](../docs/cli.md#what-holds-the-maximum-scale) explains the numbers. **Case
with no failure** opens the case of that row.

**What does the extra capacity buy?** stands below if some two variants have an
answer to it. Choose any two variants in **From** and **To**. The block gives the added
CAPEX, which counts only the equipment that the author priced, the added limit
and mean delivery with the CAPEX for each unit of them, and the earlier lines
that now join other devices. Beside them stand the largest scale of both variants
and what holds each. Where there is no price, a word says why, such as `no gain`,
`one grid step` or `no prices` in a model that prices no equipment. [What extra capacity
buys](../docs/studies.md#what-extra-capacity-buys) explains the numbers. Over
several seeds they are medians, with the number of pairs left out.

If the metrics of the study include `alpha_star`, the column **Scale α\*** gives
the same scale for each variant, whichever question is shown. Over several seeds
it is their median. A question with failures has **Scale** beside it, over its own
cases.

Each median compares the points with a reading for every variant that has
any readings in that column. If one variant has seeds 1 and 2 and the other
has 2 and 3, both medians use only seed 2. The table shows how many seeds
contributed and how many were excluded. Without a common point the median
is unavailable. Pooled draw counts and the distribution curves still cover
all selected draws.

**Offered load** beside **Delivered under failures** is what each variant offers
with no failure, and what it delivers if some of that is lost. Shares of
different loads answer different questions, so the column then says `at different
offered loads`. If all variants offer one load, a line under the table gives it
instead of the column.

The case with no failure of such a question names the boundary beside the scale.
The drawing marks the places on its side with a blue disc and outlines the
corridors in blue. The amount on a corridor is the traffic in use of its
capacity. An amount without room is left out until you zoom in, and the table
beside the drawing has them all. The nearest boundary of a case without an
established one is only in the table.

A case opens with the traffic lost and its cause, then the demands that lost it,
then the network. **Case** lists the case without a failure first, then the
greatest loss. Choose a demand to draw its route, and keep it while you
move between cases. Choose a city to open its nodes in place. **Find a link,
node or demand** searches the whole network, including parts the drawing leaves
out. Choose a node, a building, a duct or a route there to list the links
through it. **All failed links** lists everything the case took down. Each line
has the color of its fullest link. **Recompute link loads** solves the case
again when the record does not hold its loads.

If a place states `attrs.lat` and `attrs.lon`, the sites stand on a map of the
world. The outline comes with NetLab, and no coordinates leave your computer.
A place without coordinates takes those of the place around it. A point between
known ones, such as a junction, is estimated from the lengths of the elements
that lead to it: on a route from A to B it stands at its share of the length.
The estimate serves the map alone and changes no model or result. A point
between places on opposite sides of the globe has no estimate, because every way
is as short. A line follows the route of its links, and a part that several
links share is one line.

The editor draws the same map for a draft. The line under it counts the points
with coordinates, estimated and without a place. It also counts the elements
shorter than the distance between their ends, by their length or their delay,
which often means a wrong unit.

The viewer reuses a checked run within its session and verifies the file's exact
bytes. A change on disk, even in JSON formatting alone, stops answers from that
file. Reopen the record to view the new revision.

The viewer allows up to 60 seconds to verify a record, 15 seconds for a case and
90 seconds to recompute its link loads. A record is read in a worker with a
3 GiB memory budget. Model and recipe sources up to 2 MiB can open in the text
editor. Larger ones open with a read-only overview. Use **Cancel opening** during
a file read.

Drafts and batches build models under NetLab-Model's default
[row limit](../docs/cli.md#raise-the-row-limit). A saved run opens with
its own row limit. Build and solve use their own deadlines.

## Open your files and resume a study

Use `netlab ui PROJECT` with a directory grant or a single file. Open the
directory when you need dependencies or want to create a model. The
workspace recognizes these case-sensitive filenames and suffixes.

| File | Name |
|---|---|
| Run record | `*.run.json` |
| Study plan | `plan.json`, `*.plan.json` |
| Recipe | `*.recipe.yaml` or `*.recipe.yml` |
| Model source | Other `*.yaml`, `*.yml` and `*.json` files |
| Auxiliary input | `*.csv` or `*.tsv` |

Use a name such as `row.run.json` for a run record. `row.json` opens as
a model source. Opening a plan shows the study of its records, with the plan's
SHA-256 under **Details**. The records stay beside the plan in its folder.
The workspace creates runs and plans in a fresh output folder inside
the project and requires each output name to be unused. If the
filesystem cannot create the output atomically, publication fails.

The workspace and `netlab screens` share summaries of the records they have
checked. The summaries are stored under `~/Library/Caches/netlab` on macOS and
under `$XDG_CACHE_HOME/netlab` or `~/.cache/netlab` on Linux. NetLab reads
the run record directly when its cached summary is unavailable. Both remove
summaries that have gone unused for 30 days.

**Tables** exports CSV with decimal numbers and units in the column
headings. For example, an exact value of `1/2` appears as `0.5` in CSV.
Use the command's `--json` output for exact fractions. Names are exported
verbatim, including names that start with `=`, `+`, `-` or `@`.

The workspace bounds reply sizes, model expansion, worker
resources and operation time. It runs one batch and admits one costly
inspection at a time. Solves use one worker with one solver thread.
The application allows up to 60 seconds per solve and one shared
deadline of up to 30 seconds per recipe build, applied to each build
in the batch. The workspace rejects larger deadline settings before
starting the batch. The entire batch has a 180-second deadline. Rows
that have yet to publish appear as unfinished if the batch reaches it.
On macOS, memory is sampled across the owned process group, so a short
spike can fall between samples. Published rows stay available if
unfinished work is cancelled or exceeds a limit.

The workspace opens one file, record or example at a time. While it
opens, navigation, **New model** and the other files are unavailable
and the source is read-only, so the reply cannot replace text typed
after the request. If a reply from the local server is lost, the
workspace shows **Connection lost — Refresh** and reads the project
once. It does not send the request again, because the server may
already have carried it out, so check the files before you repeat a
save or a run. The last preview is no longer shown as accepted until
you run **Preview** again. If the server now has another project open
and you keep your text, **Save** is unavailable until you choose
**Refresh**. A refused read, such as a file removed from disk, shows
its reason with **Refresh**.

To resume a study, launch with the original project directory and open the plan
in its folder. The workspace checks the records against the plan. To check the
plan and the original inputs as well, including a plan received from elsewhere,
run `netlab compare` with the plan's independently retained SHA-256.
The [study plan guide](../docs/study_plan.md) explains what comparison verifies.
