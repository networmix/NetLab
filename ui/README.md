# NetLab local workspace

The workspace is NetLab in a browser. It runs on your machine, shows the
results of a study from the comparison of its variants down to a single failure,
and has an editor in which you can change a model, see its network and run it
again. It works on the same files as the `netlab` command, so you can move
between the two at any point.

## Install and open

Install NetLab on macOS or Linux as described in its
[README](../README.md#install), then run

```bash
netlab ui
```

The command starts a server on a private loopback port, prints the URL of the
session and opens it in your browser. With `--no-browser` it only prints the
URL, which you then open in full, since it contains the key of the session.
Ctrl-C in the terminal ends the session. Project files stay on your machine.

Use a current version of Chrome, Edge, Firefox or Safari. The page loads its
unit definitions as a JSON module, so the browser has to support
[import attributes](https://developer.mozilla.org/en-US/docs/Web/JavaScript/Reference/Statements/import/with)
(`with { type: "json" }`).

Running time questions requires the `netlab[sim]` extra. Without it you can
still open records that contain their answers.

## Work through a cut

Without a path, `netlab ui` copies the **Shared duct** example to a new folder
in `NetLab Examples` under your home directory, runs it and opens its study. Two
data centres exchange 80 Gb/s over two paths whose links share a duct. The
example compares three designs: the original (`shared`), one with doubled link
capacity (`upgraded`) and one that moves a link to a separate route
(`rerouted`).

1. Each variant takes a row of the study as its run finishes. For the question
   `duct-cut`, `shared` and `upgraded` lose 80 Gb/s in the cut and `rerouted`
   loses nothing. The line under the table is the claim that the example makes
   about `rerouted`. It is not established, because the study has only one
   matched pair of runs.
2. Choose the lost traffic of `shared` to see the rows behind the number, and
   open case 1 from them. All 80 Gb/s are lost because no path is left, and the
   drawing shows both failed links.
3. Choose **Files** at the top to get to the model. Expand **Project files** and
   open `shared.yaml`. The source appears on the left with its network beside
   it. Enter `PoP2` in **Find topology objects**, choose **b (DC1 ↔ PoP2)** and
   then **Go to via**. This selects `$south-via` in the text. Replace it with
   `bypass`: the next accepted preview shows the route of the link changing from
   `south-route` to `bypass`, while the model still has four links. Choose
   **Save**.
4. Open **Project files** again, tick `shared.yaml` in the **Batch** column and
   choose **Run batch**. When the batch has finished, **Open study** shows that
   the cut now loses nothing.

To return to this copy later, expand **Project location** in **Project files**
and pass the path shown there to `netlab ui`. The other examples are listed
under **Examples**:

| Example | What it shows |
| --- | --- |
| **Static and timed cut** | The same cut as a static case and as a run over time |
| **Timed outage** | A link outage over time, with forwarding tables captured at two moments |
| **Maintenance gate** | Work that waits until the network can stand one more failure |
| **Two-plane backbone** | Parallel links and a comparison of the maximum scale of two designs |
| **Metro fibre recipe** | A model that a recipe builds from an input file |
| **Leaf–spine fabric** | A larger topology |

## Compare a case with recorded delivery

A static case describes the network after routing has converged. A time question
also counts what is lost before that. The example **Static and timed cut**,
which needs `netlab[sim]` to run, asks both about one duct cut. Open it, choose
the question `duct-timeline`, and open the run of `rerouted` from **Tables**.

This run loses 10 Gb over the measured window, and the run of `shared` loses 172
Gb. **Traffic lost over time** has a bar for each interval of the record. The
case opens on the interval with the greatest loss, and choosing another bar
shows the network and its losses in that interval. The line under the bars gives
the answer of the static case with the same failure, offered load and
forwarding, if the record has one, and links to it. For `rerouted` the static
case loses nothing: the 10 Gb are lost while forwarding still follows the old
routes.

**Events over time** lists the outages, maintenance, tunnel breaks and
controller cycles of the run. When a maintenance gate makes work wait, the
entry gives the value that the gate found and its limit. The events are there
even if the record does not contain the delivery over time. The line under the
loss says from when the network is certified stable, if the run established
that, and which part of the window was measured if the run did not cover all of
it. The chart also shows when elements were worked on, waited for their work to
start or were unhealthy, on a line for each element that has such intervals in
the record. See [Follow work, health and
automation](../docs/time_runs.md#follow-work-health-and-automation).

A run always records its events, and the loss over the part of the window that
it measured. The delivery over time, the load of the links and the forwarding
tables are recorded only if they were asked for before the run started. **Static
and timed cut** asks for the delivery, which gives the bars, but not for the
other two. In a batch of your own, choose the readings under **Recorded
readings** in the batch settings. The case takes its intervals from the
delivery, so to see the load of each link in the interval that you choose,
select both **Timeline delivery** and **Timeline link loads (all links)**. On
the command line, `netlab run --loads` records both. A file with a `study` block
states its readings itself, and the workspace follows it. This is also how you
capture forwarding tables without writing Python:

```yaml
study:
  time_outputs: {delivery: true, loads: true, tables_at: [2]}
```

`tables_at` lists the times of the captures in the time unit of the model. In
Python, `TimeSelection` takes the same three settings.

The case shows the delivery and the link loads. For a summary of everything that
the run recorded over time, including the captured tables, use the command line:

```bash
netlab --json inspect RECORD --question duct-timeline --timeline 0 0
```

The summary counts the directions and intervals of the link loads and names the
captured tables. To read how the load of one direction changes, use Python as in
[Read the traffic on a link over
time](../docs/time_runs.md#read-the-traffic-on-a-link-over-time). The contents
of the tables are in the `records` of the study in
`outcome.evidence["document"]`.

## Inspect a saved run

Open a record with `netlab ui records/shared.run.json`, or choose it in
**Project files** of an open project. There are three screens. **Study**
compares the variants, **Tables** has the rows behind every number, and **Case**
shows one failure on the network.

### Study

The study has a row for each variant and a column for each metric. The heading
of a column selects the metric for the lower part of the screen, which shows its
distribution over the failures. Type a limit, or drag it along the curve, to see
the share of failures past it, the kinds of failure that contribute, and each
failed object with its worst case. For a cost metric the lower part shows the
composition of the cost instead.

Select a value in the study to open its rows in **Tables**, with the matching
filters already set. There you can sort, filter and group cases, demands, runs
and link loads, and download the rows as CSV. A filter accepts `<80` for a
percentage, `=shared` for an exact value, and any other text as a search.

Further blocks appear when the study has the data for them:

- **How often and how much does the network lose?** summarizes a question with
  draws. For each variant it gives the share of draws that lose traffic, the
  share of the volume lost, what 90% of the draws deliver of their demand, and
  how often each limit of the question is broken. The `significance` of the
  report adds confidence intervals and `bw_levels` adds other levels. You can
  choose the traffic of one priority here. The curve and the kinds of failure
  below then still cover all demands, as their headings say.
- **Bottleneck** names what stops the network from carrying more with no
  failure, if the question asks for the maximum scale. Variants and seeds held
  by one boundary stand together. Choose a scale to see the capacity of the
  boundary, the traffic that needs it at the next scale, and the use of each
  corridor. **Not established** means that no boundary was proved to be the
  cause. The closest one is then available as **The nearest boundary found**,
  but something else stops the network first. See [What holds the maximum
  scale](../docs/cli.md#what-holds-the-maximum-scale).
- **What does the extra capacity buy?** compares any two variants, chosen in
  **From** and **To**: the added cost of the equipment that has a price in the
  model, the gain in maximum scale and in mean delivery, and the cost per unit
  of each gain. A word such as `no gain` or `no prices` says why a cost per unit
  is missing. See [What extra capacity
  buys](../docs/studies.md#what-extra-capacity-buys).

Two things need care when you compare variants. First, shares of different
loads answer different questions. **Offered load** therefore stands beside
**Delivered under failures** and says `at different offered loads` when the
variants differ; if they all offer the same, one line under the table says so.
Second, the median over several seeds uses only the seeds that all variants of
a column have in common, leaving aside a variant that has no value there at
all. If one variant has seeds 1 and 2 and the other has 2 and 3, both medians
use seed 2 alone. The table gives the number of seeds used and excluded, and
shows no median if the variants have no seed in common. Draw counts and
distribution curves still cover all selected draws.

### Case

A case opens with the traffic lost and its cause, followed by the drawing of the
network and the demands that lose traffic. The **Case** list has the case
without a failure first and the others from the greatest loss down.

Choose a demand to draw it on the network; it stays selected as you move between
cases. Choose a city to open it in place. **Find a link, node or demand**
searches the whole network, including the parts that the drawing leaves out, and
a node or physical object found this way also lists the links through it. **All
failed links** lists everything that the case took down.

Lines have the color of their fullest link. If the record does not contain the
link loads, **Recompute link loads** solves the case again to get them. In a
case with no failure of a maximum-scale question, blue discs mark the places on
one side of an established bottleneck and blue outlines mark its corridors, with
the traffic in use and the capacity of each. An amount for which the drawing has
no room appears when you zoom in, and the table beside the drawing has them all.

### Map

The network is drawn on a map if places in the model state `attrs.lat` and
`attrs.lon`, and in rows otherwise. The outline of the map comes with NetLab,
and coordinates never leave your computer. Lines follow the physical routes of
their links, and links that share a stretch share its line there.

NetLab estimates the position of a place without coordinates from the places
around it and from the lengths of the elements that lead to it. The estimate
affects only the drawing. The exact rules are in
[Places on the map](../docs/python.md#places-on-the-map).

The editor draws a draft on the same map. The line under the map counts the
points with coordinates, those that are estimated and those that have no place.
It also counts the elements that are shorter, by their length or delay, than the
distance between their ends. This often means a wrong unit in the model.

## Share what you see

The address of a screen contains its question, filters, case and selected
objects, and **Copy link** copies it. The link works in any tab of the same
browser while the session runs. Once all rows have finished, it also identifies
the exact records, so it still gives the same answer after the next run. If
those records have since been replaced or changed, the page says so and offers
**Show current records**.

To give an answer to another person, send the run file. They can open it in
their own workspace or read the same case from the command line, where
`content_sha256` identifies the record:

```bash
netlab --json inspect RECORD --question duct-cut --case 1
```

[Explore a checked run](../docs/python.md#explore-a-checked-run) describes the same
data in Python.

## Edit and check a model

Open a folder with `netlab ui PROJECT`, or a single file with
`netlab ui PROJECT/shared.yaml`. You need the folder to select libraries and
recipe inputs or to create a model.

To create one, go to its folder in **Project files**, choose **New model** and
enter a file name. **Save location** shows the full path that **Save** will use.
If you have moved to another folder in the meantime, return to the intended one
and save again; the draft stays open.

### Draft and preview

The source stays on the left, and the buttons at the top choose what stands
beside it: **Network** for the preview or **Run** for the batch and its
settings. Drag the separator to change the width, or focus it and use the arrow
keys, **Home** and **End**. **Model**, **Split** and **Network** above the
source show the text, both sides or the preview alone, always of the same draft.
In a window up to 768 px wide **Split** has room for one side at a time, and a
button switches between them.

NetLab checks the draft shortly after each edit or change of inputs. If the
model is refused, the errors link to their places in the source, and the last
valid network stays, dimmed and without its values, until a draft is accepted
again. **Preview** repeats the check at any time.

The preview draws the network as a case does, but without a failure. Choose a
city or site to see its inside, and any place, line or route to list its
objects. An object shows its values and, where NetLab can locate them in this
source, the buttons that select its declaration or a value such as `via` in the
text. **Layers** separates the links from their physical routes on a map.

Below the drawing, the preview lists what changed since the last accepted draft
of the file, as long as the selected inputs are the same. The drawing, search
and counts always cover the whole model. In a large model the comparison covers
only some of the objects and says how many it leaves out, and an object first
shows part of its route, with a button that lists the rest.

### Write in the source

| Keys | Action |
| --- | --- |
| **Ctrl+F** / **Command+F** | Open **Find in text**, which also searches folded text |
| **Enter**, **Shift+Enter** in **Find** | Go to the next or previous match |
| **Ctrl+Z** / **Command+Z** | Undo an edit, or one **Replace all** as a whole |
| **Ctrl+S** / **Command+S** | Save |
| **Ctrl+Space** | Suggest field names and names defined in the model |
| **Tab** | Move to the next control; it does not indent the text |

The search is literal and ignores case unless you select **Match case**.
**Outline** lists the sections and fields of the source and moves to the one you
choose. Suggestions cover common fields and the names that the current text, the
last accepted preview and the list of files provide. They are a convenience, and
only the check of the whole model decides whether it is valid.

### Save and run

**Save** checks the model and writes it. A batch always uses saved files,
together with the inputs you selected for each. Select every file that a recipe
reads. The same selection appears under the source and in **Batch settings**. If
a selected input changes on disk, clear its checkbox and select it again; if the
source itself changes, use **Reopen source**. You can run all questions of a
saved file without previewing it, but choosing some of them requires an accepted
preview.

A file with a `study` section runs as a whole. Open it and choose **Run study**.
The rows, questions and metrics come from the file, so only the inputs and
deadlines are left to set. **Previewed row** selects the row that the preview
shows, and **Previous answer** puts the answer of the saved records beside the
source, with the version of the file that gave it. The workspace runs a study by
itself and with up to 32 rows. Use `netlab run FILE` for a larger one.

**Batch progress** follows a run, and **Cancel batch** stops the work that has
not finished. Records that are already published stay. If a row is refused or
incomplete, the study gives the reason. A broken limit is not a failure of the
run but its answer.

Each batch writes to a new folder in the project, so earlier records are never
replaced. The study shows the last batch until you open other records. **Refresh
files** updates the list when a command in a terminal has written to the folder.
Opening another file or record asks before it discards an unsaved draft.

### Automate the editor

For browser automation, find **Source text** by its accessible name and wait for
the status named **Source validation**. Its `data-preview-state` is `pending` or
`checking` before the answer, then `accepted` or the kind of failure.
`data-source-id`, `data-source-revision`, `data-draft-version` and
`data-preview-request` identify the draft that was checked, and
`data-object-ref` on **Selected topology object** identifies the selected
object. Treat **Save**, **Run batch** and **Batch progress** as separate steps,
and use the `content_sha256` of a record to confirm which publication you
opened.

## Open your files and resume a study

The workspace recognizes files by their names, and case matters:

| File | Name |
|---|---|
| Run record | `*.run.json` |
| Study plan | `plan.json`, `*.plan.json` |
| Recipe | `*.recipe.yaml` or `*.recipe.yml` |
| Model source | Other `*.yaml`, `*.yml` and `*.json` files |
| Auxiliary input | `*.csv` or `*.tsv` |

A record therefore needs a name such as `row.run.json`; `row.json` would open as
a model.

To resume a study, open the folder containing its plan and records, and choose
the plan. You can move the folder with its contents. The workspace checks each
record beside the plan against its publication receipt and shows the SHA-256 of
the plan under **Details**. It does
not check the original inputs. Use `netlab compare` for that, with a SHA-256 of
the plan that you have kept separately, and always do so for a plan received
from someone else. See [Save and reopen a study](../docs/study_plan.md).

If a file changes on disk while you read it, even in its formatting alone, the
workspace stops answering from it until you open it again.

The CSV files of **Tables** have decimal numbers, with units in the column
headings: an exact value of `1/2` is written as `0.5`. For exact fractions use
the `--json` output of the command. Names are written unchanged, including those
that start with `=`, `+`, `-` or `@`, which a spreadsheet may take for formulas.

Checked records are summarized once, and `netlab screens` uses the same
summaries. They are stored in `~/Library/Caches/netlab` on macOS, and in
`$XDG_CACHE_HOME/netlab` or `~/.cache/netlab` on Linux. A summary that is
missing is made again from its record, and one that has not been used for 30
days is removed.

### Lost connection

If the browser gets no reply from the server, the page shows **Connection lost —
Refresh** and reads the project once. It does not repeat your request, because
the server may have carried it out: check the files before you save or run
again, and use **Preview** to have the draft checked anew. If the server has
another project open by then, you can keep your text, but **Save** is
unavailable until you choose **Refresh**.

### Limits

The workspace limits the work it accepts, so that one large model or record
cannot take over the machine. Use the command line for work that needs more.

| Work | Limit |
| --- | --- |
| Batch | One row at a time by default, up to 32 rows per batch |
| Solve | 60 seconds for each row, on one thread |
| Recipe build | 30 seconds for each build; 600 seconds with a map from Census data |
| Checking a draft, also before **Save** | 15 seconds by default, of which 10 for building its recipe |
| Source in the text editor | 2 MiB; a larger file opens as a read-only overview |
| Opening a record | 60 seconds and 3 GiB of memory |
| Showing a case | 15 seconds, or 90 seconds to recompute link loads |

Use `netlab ui --solve-seconds 3600 --build-seconds 600 --rows-at-once 6`
to start with the highest solve, build and concurrency limits. If
you set `--build-seconds`, it also limits a map from Census data. A solve
deadline applies to one row, and a build deadline applies to one recipe. The
workspace allocates up to 3 GiB per running row, and up to 12 GiB when the row
generates a map from Census data. You can set shorter deadlines for solves and
builds in **Batch settings**. When the batch reaches its limit, rows that are
not yet published are marked as unfinished and the published ones stay. **Cancel opening** stops the reading of
a large file. On macOS the memory use is sampled, so a short peak above the
limit can go unnoticed.

Drafts and batches also follow NetLab-Model's default
[row limit](../docs/cli.md#raise-the-row-limit). A saved record opens with the row
limit it was made with.
