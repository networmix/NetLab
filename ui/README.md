# NetLab local workspace

Open the shared-duct example to see why doubling link capacity leaves
DC2 without its 80 Gb/s after a cut, and how the bypass keeps it connected.

## Install and open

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
   **Shared duct** example. In **Case explorer** (**Case** in the
   navigation), choose `shared` in **Run variant**, question `duct-cut`,
   and **Case 1 · duct**. Select `duct` in **Physical
   topology** to see links `a` and `b` in **Logical topology**. The cut
   delivers 0 Gb/s of the 80 Gb/s offer.
2. Choose `upgraded` and then `rerouted` in **Run variant**. The same case
   stays selected. The upgrade
   also delivers 0 Gb/s. The rerouted case delivers 80 Gb/s. Read the loss and
   limit above the diagrams for the violated case. Open **Case details**
   to see the demand's offered and delivered rates.
3. Open **Compare** after the example publishes its plan, then select
   **Compare selected files**. Read the baseline, matched rows and the
   claim's estimate and conclusion. **Planned pairs** includes pairs with
   unavailable readings. In this example the `gain` claim for `rerouted`
   shows an estimate from one usable pair and remains not established.
   In **Project**, copy
   **Plan SHA-256** from the **Study plan** panel and keep it separately
   from the project. Expand **Project location** in **Project files** and
   copy **Project path** to reopen the same example.
4. Compare before you edit. The plan records the SHA-256 of each original
   input, and **Compare selected files** checks the selected inputs against
   it. After **Save**, `shared.yaml` no longer has the recorded content, so
   the plan's comparison stops with **Comparison unavailable** and
   `shared.yaml changed since preparation`. Its run records are unchanged.
   In **Project**, open `shared.yaml` in **Project files**. In the **Split**
   view, find `b` in **Find topology objects** and select
   **Link b · DC1 ↔ PoP2**. Choose **Go to via**, which selects
   `$south-via`, and type `bypass`.
   The next accepted preview shows the route changing from `south-route`
   to `bypass` while the model still has four links. Choose **Save**. Open
   **Project files** again, check **Run shared.yaml**, close **Project
   files** and choose **Run batch**.
   Follow **Batch progress** until publication.
   In **Results**, choose `duct-cut` in the `shared.yaml` row, choose
   **Case 1 · duct-down** in **Case** and choose **Open case**. The cut now
   delivers 80 of 80 Gb/s. **Cancel batch** stops unfinished work.
   Published records stay available. Open a refused or incomplete row to
   read its reason. A violated bound is a completed answer.

In **Project**, **Examples** also offers **Timed outage** and **Maintenance
gate**. With Sim installed, open their **Timeline** to inspect delivery,
coverage, forwarding stability and the gate decisions. **Two-plane
backbone** shows parallel links and a paired study. Use **Metro fibre
recipe** to try a recipe with a local input, or **Leaf–spine fabric** to
explore a larger topology.

## Compare a case with recorded delivery

1. In **Project**, open **Static and timed cut** from **Examples**. After
   publication, choose the `rerouted` run, question `duct-cut` and **Case 1 ·
   duct**. Select `b` in **Topology objects** to see **Link b · DC1 ↔ PoP2**
   and its carrier `bypass`. Choose `sync` under **Demand**. The carrier
   describes the selected link. The delivery readings belong to the demand.
2. Enter `1.1` in **Time instant** and choose **Compare with time**. The field
   shows the record's unit and accepts decimals and fractions. For the
   bypass, the static case delivers 80 of 80 Gb/s and the recorded delivery
   is 40 of 80 Gb/s in [1.1, 1.25) s. Loss over the four-second window is
   10 Gb. Repeat with the `shared` run, where `b` uses `south-route` and both
   answers deliver 0 of 80 Gb/s. **Comparison details** shows 160 Gb lost
   under the matching conditions and 12 Gb in the following unaffected
   period, for 172 Gb over the window.
3. Use **Open full timeline** to see the selected instant, expansion and
   interval in the time plot and delivery table. **Back to case** returns to
   the original choice and camera. **Plan** and **Isometric** use the same
   topology. **Logical** and **Physical** set the active layer.

Comparison requires a deterministic down outage on a complete static
placement, matching effective forwarding, causes, offers and excused rates,
and matching demands with one expansion each and complete recorded delivery. Leave
**Time instant** empty to browse possible matches. If several observations
match, choose one in **Recorded observation**. For a large record, narrow
the search with an instant or demand. If comparison is unavailable or the
search budget is exceeded, read the reason and use the ordinary
**Timeline** for independent inspection. The example requires Sim to run.
Saved records can be opened with the base installation. To publish new
delivery observations after editing, select **Timeline delivery** when
running the batch.

### Transfer the exact selection

With an object selected, choose **Copy focus** in **Case explorer**. Wait
for **Focus text ready to copy**, then copy the selected **Focus text**
with the system copy command. Share the saved run file and the text.
In a new session, open the same run file in **Case explorer**, choose
**Restore focus**, paste the JSON into **Focus text**, then choose
**Apply focus**. You can apply the text while a time question is selected.
Wait for **Focus restored** or the reason for refusal.
The panel reports **Checking focus…** and exposes `aria-busy="true"` while
the selection is being checked. Escape closes the text form.

A static focus carries the exact case, object, optional demand or expansion,
and view. Choose **No demand** to transfer an empty flow selection. A focus
with time also carries the recorded question, study, run and exact instant.
For automation, read the case and time evidence separately from the same
publication and verify that both responses have the same `row` and
`content_sha256` before assembling the block.

```bash
netlab --json inspect RECORD --question duct-cut --case 1
netlab --json inspect RECORD --question duct-timeline --timeline 0 0
```

For static focus, the case command is sufficient. The [checked run explorer
API](../docs/python.md#explore-a-checked-run) defines the selection fields
and response statuses.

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
**Network** shows its preview, **Results** shows batch progress, run results
and batch settings, and **Case**, **Timeline** and **Compare** show the
selected run. Changing the view keeps the draft, its selection and its check.
Drag the separator, or focus it and use the arrow keys, **Home** and **End**,
to change the width of the source. **Project files** closes when a source
opens; open it again from its summary and close it with **Escape**.

**Model**, **Split** and **Network** share one draft. **Network** shows its
preview across the work area in place of the chosen view. In Split up to 768 px
wide, one side shows at a time: **Show source** and the button named after
the chosen view, such as **Show case**, switch it. **Find in text**
searches the whole draft, including folded text. **Find topology objects**
searches the accepted view by name or endpoint. The object picker preserves
the wire name and both endpoints even where the diagram uses shorter labels.
In a very dense diagram, some names may appear only in that list.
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
automatically after editing or changing inputs and takes the old topology out
of view while it checks. **Preview** retries the check. Follow any reported SDK
location to correct the draft. The preview compares an accepted draft with the
last accepted preview of that file when the selected inputs agree in
role and order. Counts describe the whole model. In a neighborhood, the
diagram and comparison cover only the displayed objects and available fields.
Search also matches the endpoints of physical objects. A neighborhood may
show only part of a route or demand, as indicated next to its lists.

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

Open a saved record from **Project files** or from **Artifacts** in the project
menu. Opening a record or another file asks before discarding an unsaved
draft; changing the view does not. Canceling or failing to open the record
leaves that draft available for editing. The line at the bottom names the
file being opened and counts the seconds. **Refresh files** in **Project
files** lists the open folder again, for example after a run from the command
line has written a record there. While a save, an open or a batch
start is in progress, the view stays until it finishes. When two open runs
have the same name, the lists add the file of each.

**Run provenance** attributes answers to their checked record. Expand
**Details** to compare input bytes in role and order, input paths and the
built model document. A comment can change the source bytes and leave the
built document unchanged. A renamed copy can retain its bytes and change
its input path. If the record and checked draft cannot establish which
inputs a recipe used, the comparison reports unknown. A failed launch
leaves earlier publications available.

For keyboard or browser automation, open **Source text** by its accessible
name and wait on the named **Source validation** status. Its
`data-preview-state` reports `pending`, `checking`, `accepted` or the current
failure state. `data-source-id`, `data-source-revision`, `data-draft-version`
and `data-preview-request` identify the checked draft. `data-object-ref` on
**Selected topology object** gives the typed identity of the selection.
**Run provenance** exposes separate `data-inputs`, `data-paths` and
`data-document` values for the record comparison.
Use **Save**, **Run batch** and **Batch progress** as separate actions and
observations. Use the record digest to verify a reopened publication, for example
`netlab --json inspect RECORD --question duct-cut --case 1`.

## Inspect a saved run

Open a published record with `netlab ui records/shared.run.json`, or
select it in an open project. **Results** shows the
[summary](../docs/cli.md#read-verdicts) that `netlab inspect` prints: for a
placement, the healthy delivery, the worst case with its loss, BW@90 and
BAC. **Open case** opens the worst case that a line names, and **Open
timeline** opens the time run. In **Case explorer**, choose a question
and a case. Use the linked topology and **Case details** to follow a
failure to its affected links and demands. For a time question, open
its **Timeline**. It opens on the run with the greatest loss, or on the
first incomplete run. There **Link load** lists where traffic was lost and
shows a link's traffic and loss over time. To record them, select
**Timeline link loads (all links)** in the batch settings.

**Case** lists every case with its answer and its weight in the study.
For a placement, **Order** starts with the greatest loss, so the first case
is the worst one of the summary, and the question opens on it. Choose **Case number** for the order of the
record. The number is the one that `netlab inspect --case` takes. A list with
several failure studies names the study of each case.

A long list has pages of 32 cases. **Previous cases** and **Next cases** open
the first case on the new page. To open a case by number, enter it in **Case
offset** and choose **Go to case** or press Enter. Offset 0 is the first case,
and offset 19900 is the last in a question with 19,901 cases.
In **Project**, a paged question has **Open full case explorer**.
When switching runs, select the case yourself if either cause preview
is incomplete. Automatic matching requires the full causes on both runs.

**Network by site** draws the whole network with one mark for each site and
the links between them. It opens by itself above the topology for a network too
large to draw in full, and otherwise is closed below it. The colors show what
the case took down. A circle stands where demands go and shows how much of their
traffic was lost on the way, on one scale for all cases of the run. The list
below names those demands, the greatest loss first, each with its cause: no path
or not enough capacity. A click draws one. Select a site or a line for its nodes
or for the ends of its links, and choose one to open it in the topology below.
The **Network** view of a model or recipe has the same drawing without a case.

If a place states `attrs.lat` and `attrs.lon`, the sites stand on a map of the
world; otherwise they stand in a ring. The outline comes with NetLab, and no
coordinates leave your computer. A place without coordinates takes those of the
place around it. A point between known ones, such as a junction, is estimated
from the lengths of the elements that lead to it: on a route from A to B it
stands at its share of the length. The estimate serves the map alone and
changes no model or result. A dashed mark is an estimated site. The lines under
the map count the points with coordinates, estimated and without a place. They
also name elements shorter than the distance between their ends, by their
length or their delay, which often means a wrong unit. A point between places on
opposite sides of the globe has no estimate, because every way is as short.

A line follows the route of its links, and a part that several links share is
one line. Its width shows their capacity. A red line or cross marks what
failed, and an amber line the links that lost capacity. Sites at one point are
one mark with their number. Zoom in to see them in a ring.

Large topologies open around a selected object. Use **Find topology
objects** and **Object type** to search by address or wire endpoint.
For example, select **Links**, search for `leaf[1]`, and choose **Find**.
If several results are named `fabric`, choose the entry with both
`leaf[1]` and the spine you want, such as `spine[2]`. Open it to see its
directions, capacities and related physical objects.
Page through **Related objects** at a busy junction
or use **Affected links** to find links hit by the case. **Return to case**
restores the initial neighborhood. Counts show the scope of the view,
including omitted objects. The down-link count describes links or
directions that are down. **Affected links** can also include links with
partial circuit loss or other effects. When a wire's delay is deferred,
use **Resolve delay** to request it. Each direction shows its available
delay, including a measured zero, or its deferred or unavailable status.

Expand **More case evidence** for omitted case facts or the full route
details of the selected object. Under **Evidence section**, choose
**Route segments** for a physical route or **Link carriers** for a link.
These pages preserve the original order, repeated segments and configured
circuit counts where available. Use **Previous evidence** and **Next
evidence** to browse the whole section.

The viewer reuses a checked run within its inspection session and
verifies the file's exact bytes. If the file changes on disk, even if
only its JSON formatting changes, the viewer invalidates the selection.
Reopen the record to view the new revision.

The saved-run viewer allows up to 60 seconds for initial verification,
15 seconds for ordinary inspection and 90 seconds when explicitly resolving
delay. It inspects one run at a time in a worker with a 3 GiB memory budget.
Each view has a 4 MiB reply ceiling. Model and recipe sources up to 2 MiB
can open in the text editor. Larger ones open with a read-only overview.
Use **Cancel opening** during a file read.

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
a model source. Select the file revisions for preview, save, run and comparison.
Opening just a plan shows its report and planned rows. Open
the project folder containing the plan and all its original files to compare.
The workspace creates runs and plans in a fresh output folder inside
the project and requires each output name to be unused. If the
filesystem cannot create the output atomically, publication fails.
Results lists the verified publications with their short answers. An answer
too long for the list gives way to a note. Open the row and expand Run summary
to read it as the command line prints it. Each view has its own reply limit. Opening a
published record checks its identity again.

Screen summaries are stored under `~/Library/Caches/netlab` on macOS and
under `$XDG_CACHE_HOME/netlab` or `~/.cache/netlab` on Linux. NetLab reads
the run record directly when its cached summary is unavailable. At
startup it removes summaries that have gone unused for 30 days.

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

To resume a study, launch with the original project directory, navigate
to the folder holding the plan, then open **Compare**. Choose the plan
and select **Compare study**. The plan identifies the records and original
inputs. For a plan received from elsewhere, expand **Verify a plan
received from elsewhere** and enter its independently retained SHA-256.
Compare uses the same checks and summary as the CLI. Its worker group
has a 12 GiB memory budget and a five-minute deadline. Use
**Cancel comparison** to stop the check.
The [study plan guide](../docs/study_plan.md) explains what comparison verifies.
